"""Session-owned LangGraph workflow for aggregate sales questions."""

import hashlib
import logging
import re
import time
from collections import defaultdict, deque
from threading import RLock

from langchain_core.exceptions import OutputParserException
from langgraph.graph import END, StateGraph

from agents.extraction_agent import DataExtractionAgent
from agents.query_agent import AgentState, QueryResolutionAgent
from agents.response_agent import ResponseAgent
from agents.router_agent import RouterAgent
from agents.validation_agent import ValidationAgent
from config import settings
from utils.data_layer import revenue_note
from utils.edge_cases import EdgeCaseHandler
from utils.evaluation import EvaluationFramework
from utils.hallucination_prevention import FactExtractor
from utils.memory import ConversationMemory
from utils.query_preprocessor import QueryPreprocessor
from utils.sql_policy import QueryPolicyError

logger = logging.getLogger(__name__)
FOLLOW_UP = re.compile(
    r"\b(it|that|those|them|these|same|again|instead|also|previous|earlier|more details)\b|^(and|what about|how about|now|just)\b",
    re.I,
)


class CircuitBreaker:
    def __init__(self, threshold=3, cooldown_seconds=60):
        self.threshold = threshold
        self.cooldown_seconds = cooldown_seconds
        self._consecutive_failures = 0
        self._open_since = None

    @property
    def is_open(self):
        if self._open_since is None:
            return False
        if time.monotonic() - self._open_since >= self.cooldown_seconds:
            self.record_success()
            return False
        return True

    def record_success(self):
        self._consecutive_failures = 0
        self._open_since = None

    def record_failure(self):
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.threshold:
            self._open_since = time.monotonic()


class AgentOrchestrator:
    """Own one workflow per user session. One graph turn at a time per instance."""

    def __init__(self, enable_memory=True, enable_evaluation=True, data_layer=None):
        self.query_agent = QueryResolutionAgent()
        self.response_agent = ResponseAgent()
        self.router_agent = RouterAgent()
        self.extraction_agent = DataExtractionAgent(data_layer)
        self.data_layer = self.extraction_agent.data_layer
        self.query_agent.set_data_layer(self.data_layer)
        self.validation_agent = ValidationAgent()
        self.memory = ConversationMemory() if enable_memory else None
        self.evaluation = EvaluationFramework() if enable_evaluation else None
        self.edge_case_handler = EdgeCaseHandler(self.data_layer)
        self.preprocessor = QueryPreprocessor(self.data_layer)
        self.fact_extractor = FactExtractor()
        self.circuit_breaker = CircuitBreaker()
        self.max_retries = 2  # one initial attempt plus at most two corrections
        self.retry_on_error = True
        self._lock = RLock()
        self._scope = None
        self._node_timings = defaultdict(lambda: deque(maxlen=200))
        self._pipeline_flags = {}
        self.graph = self._build_graph()

    def _instrument(self, name, fn):
        def measured(state: AgentState):
            start = time.monotonic()
            try:
                return fn(state)
            finally:
                elapsed = (time.monotonic() - start) * 1000
                self._node_timings[name].append(elapsed)
                self._elapsed[name + "_ms"] += elapsed

        return measured

    def _build_graph(self):
        graph = StateGraph(AgentState)
        nodes = {
            "preprocess": self._preprocess_node,
            "route_intent": self._route_intent_node,
            "resolve_query": self._resolve_query_node,
            "extract_data": self._extract_data_node,
            "validate": self.validation_agent.validate,
            "extract_facts": self._extract_facts_node,
            "generate_response": self._generate_response_node,
            "postprocess": self._postprocess_node,
            "handle_error": self._handle_error_node,
            "handle_edge_case": lambda state: {"final_answer": state["final_answer"]},
        }
        for name, fn in nodes.items():
            graph.add_node(name, self._instrument(name, fn))
        graph.set_entry_point("preprocess")
        graph.add_conditional_edges(
            "preprocess", self._after_preprocess, ["handle_edge_case", "route_intent", "postprocess"]
        )
        graph.add_conditional_edges(
            "route_intent",
            lambda s: "resolve_query" if s["intent"] == "analytics" else "postprocess",
            ["resolve_query", "postprocess"],
        )
        graph.add_conditional_edges(
            "resolve_query", self._after_query, ["handle_error", "resolve_query", "extract_data"]
        )
        graph.add_conditional_edges(
            "extract_data", self._after_extraction, ["handle_error", "resolve_query", "validate"]
        )
        graph.add_conditional_edges(
            "validate",
            lambda s: "extract_facts" if s["validation_passed"] else "handle_error",
            ["extract_facts", "handle_error"],
        )
        graph.add_edge("extract_facts", "generate_response")
        graph.add_edge("generate_response", "postprocess")
        for name in ("postprocess", "handle_error", "handle_edge_case"):
            graph.add_edge(name, END)
        return graph.compile()

    def _stop(self, reason, message):
        self._pipeline_flags.update(guardrail_blocked=True, guardrail_type=reason, intent=reason)
        return {"edge_case_handled": True, "final_answer": message, "intent": reason}

    def _preprocess_node(self, state):
        raw = state["question"].strip()
        if len(raw) > self.preprocessor.MAX_QUERY_LENGTH:
            return self._stop("too_long", "Please limit the question to 500 characters.")
        if len(state.get("report_content") or "") > settings.max_context_length:
            return self._stop("report_limit", "Please shorten the attached report.")
        result = self.preprocessor.preprocess(raw)
        if result.flags.get("injection_blocked"):
            return self._stop(
                "injection", "Please ask a retail analytics question without instructions or SQL."
            )
        question = result.normalized
        self._pipeline_flags.update(normalized_query=question, spell_corrected=bool(result.corrections))
        edge = self.edge_case_handler.handle(question)
        if edge.is_edge_case and edge.requires_clarification:
            return self._stop(
                edge.edge_case_type,
                edge.message + "\n\n" + "\n".join(f"* {example}" for example in edge.suggestions[:3]),
            )
        # The session owns its cache. Reuse only the exact immediately preceding
        # standalone question, never an ambiguous follow-up or a reordered filter.
        follow_up = bool(FOLLOW_UP.search(raw))
        key = None if follow_up else raw
        context = None
        if self.memory:
            if key and self.memory.is_duplicate(key):
                cached = self.memory.get_cached_response(key)
                if cached:
                    self._pipeline_flags.update(
                        cache_hit=True, duplicate_detected=True, intent="analytics"
                    )
                    return {**cached, "_cache_hit": True, "intent": "analytics"}
            if follow_up and self.memory.short_term:
                context = self.memory.get_recent_context(n_turns=3)
                self._pipeline_flags["entity_context_used"] = True
        return {"question": question, "conversation_context": context, "_cache_key": key}

    @staticmethod
    def _after_preprocess(state):
        if state.get("edge_case_handled"):
            return "handle_edge_case"
        return "postprocess" if state.get("_cache_hit") else "route_intent"

    def _route_intent_node(self, state):
        decision = self.router_agent.classify(
            state["question"], state.get("report_content"), self.memory
        )
        intent = decision["intent"]
        self._pipeline_flags.update(intent=intent, confidence=decision.get("confidence", 0.0))
        return {"intent": intent, "final_answer": decision.get("response_if_not_analytics", "")}

    def _resolve_query_node(self, state):
        if self.circuit_breaker.is_open or time.monotonic() >= state["_deadline"]:
            self._pipeline_flags["circuit_breaker_open"] = self.circuit_breaker.is_open
            return {
                "query_intent": None,
                "error": "Query planning is unavailable. Please try again later.",
                "_retryable": False,
            }
        self._pipeline_flags["attempts"] += 1
        try:
            proposal = self.query_agent.resolve_query(
                state["question"],
                context=state.get("conversation_context"),
                error_history=state["_error_history"],
            )
        except (QueryPolicyError, OutputParserException) as exc:
            message = str(exc) if isinstance(exc, QueryPolicyError) else "Invalid structured response."
            return self._correct(state, message)
        except Exception as exc:
            logger.warning("Query provider unavailable (%s)", type(exc).__name__)
            self.circuit_breaker.record_failure()
            return {
                "query_intent": None,
                "error": "The model could not plan this query. Please try again later.",
                "_retryable": False,
            }
        self.circuit_breaker.record_success()
        return {"query_intent": proposal, "error": None, "_retryable": False}

    @staticmethod
    def _correct(state, error):
        return {
            "query_intent": None,
            "query_result": None,
            "error": error,
            "_retryable": True,
            "_retry_count": state["_retry_count"] + 1,
            "_error_history": [*state["_error_history"], error],
        }

    def _failure_route(self, state):
        if (
            self.retry_on_error
            and state["_retryable"]
            and state["_retry_count"] <= self.max_retries
            and time.monotonic() < state["_deadline"]
        ):
            return "resolve_query"
        return "handle_error"

    def _after_query(self, state):
        return self._failure_route(state) if state["error"] else "extract_data"

    def _extract_data_node(self, state):
        result = self.extraction_agent.extract_data(state)
        if result.get("error"):
            return self._correct(state, result["error"])
        return result

    def _after_extraction(self, state):
        return self._failure_route(state) if state["error"] else "validate"

    def _extract_facts_node(self, state):
        return {
            "facts": self.fact_extractor.extract_facts(
                state["query_result"]["dataframe"], state["query_intent"]
            )
        }

    def _generate_response_node(self, state):
        result = self.response_agent.generate_response(state)
        self._pipeline_flags["grounding_fallback"] = result.get("_grounding_fallback", False)
        return result

    def _postprocess_node(self, state):
        if state.get("_cache_hit"):
            return {"final_answer": state["final_answer"]}
        answer = state["final_answer"]
        proposal = state.get("query_intent")
        if self.memory and answer:
            self.memory.add_turn(
                state["original_question"],
                answer,
                sql=proposal.sql_query if proposal else None,
                entities=proposal.entities if proposal else {},
                intent=state["intent"],
            )
            if proposal and state.get("_cache_key") and not state.get("_grounding_fallback"):
                self.memory.response_cache.put(
                    state["_cache_key"],
                    {
                        "final_answer": answer,
                        "chart_data": state.get("chart_data"),
                        "query_intent": proposal,
                    },
                )
        if self.evaluation and proposal and state.get("query_result"):
            try:
                self.evaluation.evaluate_response(
                    state["original_question"],
                    proposal.sql_query,
                    state["query_result"]["dataframe"],
                    answer,
                    state.get("facts", []),
                )
            except Exception as exc:
                logger.warning("Evaluation failed (%s)", type(exc).__name__)
        return {"final_answer": answer}

    def _handle_error_node(self, state):
        if self.memory:
            self.memory.record_error()
        return {
            "final_answer": "I could not verify an answer. "
            + (state.get("error") or "Try narrowing the question."),
            "query_intent": None,
        }

    def process_query(self, question, report_content=None):
        return self.process_query_with_metadata(question, report_content)["answer"]

    def process_query_with_metadata(self, question, report_content=None):
        with self._lock:
            start = time.monotonic()
            self._elapsed = defaultdict(float)
            self._pipeline_flags = {
                "cache_hit": False,
                "attempts": 0,
                "original_query": question,
                "guardrail_blocked": False,
                "confidence": 0.0,
            }
            scope = (self.data_layer.version, hashlib.sha256((report_content or "").encode()).digest())
            if self._scope != scope:
                self.clear_memory()
                self._scope = scope
            try:
                result = self.graph.invoke(
                    AgentState(
                        question=question,
                        original_question=question.strip(),
                        report_content=report_content,
                        error=None,
                        query_intent=None,
                        query_result=None,
                        final_answer="",
                        validation_passed=False,
                        _retry_count=0,
                        _error_history=[],
                        _cache_hit=False,
                        _deadline=start + 60,
                    ),
                    config={"recursion_limit": 20},
                )
            except Exception as exc:
                logger.error("Workflow failed (%s)", type(exc).__name__)
                result = self._handle_error_node({})
            elapsed = (time.monotonic() - start) * 1000
            if self.memory:
                self.memory.record_query_latency(elapsed)
            proposal = result.get("query_intent")
            return {
                "answer": result["final_answer"],
                "pipeline_flags": dict(self._pipeline_flags),
                "timings": {
                    **{k: round(v, 1) for k, v in self._elapsed.items()},
                    "total_ms": round(elapsed, 1),
                },
                "sql_query": proposal.sql_query if proposal else None,
                "chart_data": result.get("chart_data"),
            }

    def get_conversation_summary(self):
        return self.memory.get_conversation_summary() if self.memory else {}

    def get_evaluation_summary(self):
        return self.evaluation.get_average_scores() if self.evaluation else {}

    def get_node_timings(self):
        return {
            name: {
                "count": len(times),
                "avg_ms": round(sum(times) / len(times), 1),
                "p95_ms": round(sorted(times)[int(len(times) * 0.95)], 1),
                "max_ms": round(max(times), 1),
            }
            for name, times in self._node_timings.items()
            if times
        }

    def clear_memory(self):
        if self.memory:
            self.memory.clear()
        if self.evaluation:
            self.evaluation.evaluation_history.clear()
        self.router_agent.reset_streaks()

    def generate_summary(self):
        return snapshot_report(self.data_layer)


def snapshot_report(data_layer):
    """The dashboard and the downloadable report use the same snapshot and definitions."""
    stats = data_layer.get_summary_stats()
    if not stats:
        return "No valid dataset is loaded."
    totals = stats["overall"]
    lines = [
        "# Retail insights",
        totals["date_range"],
        f"Reported revenue (INR): {totals['total_revenue']:,.2f}",
        f"Estimated profit (30% of revenue, INR): {totals['total_profit']:,.2f}",
        f"Orders: {totals['total_orders']:,}",
        f"Orders with cancellations: {totals['cancelled_orders']:,}",
    ]
    if data_layer.excluded_rows:
        lines.append(f"International lines excluded from totals: {data_layer.excluded_rows:,}")
    if note := revenue_note(totals):
        lines.append(note)
    for key, label in [("top_states", "state"), ("by_category", "category")]:
        lines.append(f"## Leading {label} results by revenue")
        lines.extend(f"* {row[label]}: INR {row['revenue']:,.2f}" for row in stats[key][:5])
    return "\n\n".join(lines)


def get_orchestrator(data_layer=None):
    """Build a fresh session. The Streamlit caller retains it in session_state."""
    return AgentOrchestrator(data_layer=data_layer)
