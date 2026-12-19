"""Handle common input errors and enforce a per-session request budget."""

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class EdgeCaseResult:
    """Result of edge case handling"""

    is_edge_case: bool
    edge_case_type: Optional[str]
    message: Optional[str]
    suggestions: List[str]
    modified_question: Optional[str]
    requires_clarification: bool
    metadata: Dict[str, Any] = field(default_factory=dict)


class RateLimiter:
    """Simple sliding-window rate limiter."""

    def __init__(self, max_requests: int = 15, window_seconds: int = 60):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._timestamps: List[float] = []

    def check(self) -> bool:
        """Returns True if rate limit is exceeded."""
        now = time.time()
        cutoff = now - self.window_seconds
        self._timestamps = [t for t in self._timestamps if t > cutoff]
        self._timestamps.append(now)
        return len(self._timestamps) > self.max_requests

    @property
    def current_rate(self) -> int:
        now = time.time()
        cutoff = now - self.window_seconds
        return sum(1 for t in self._timestamps if t > cutoff)


class EdgeCaseHandler:
    """Validate questions against the current snapshot."""

    def __init__(self, data_layer=None):
        self.data_layer = data_layer
        self.rate_limiter = RateLimiter(max_requests=15, window_seconds=60)

        # Out of scope patterns
        self.out_of_scope_patterns = [
            r"\b(weather|news|politics|recipes?|movies?|music|games?)\b",
            r"\b(who is|what is the capital|tell me about|biography)\b",
            r"\b(joke|story|poem|song|lyrics)\b",
            r"\b(calculate|compute|solve)(?!.*\b(sales|revenue|profit|orders?)\b)\b",
            r"\b(code|program|debug|compile|script)\b",
            r"\b(medical|health|diagnosis|symptoms)\b",
            r"\b(stock\s*market|crypto|bitcoin|invest)\b",
        ]

        # Retail domain keywords
        self.retail_keywords = [
            "sales",
            "revenue",
            "profit",
            "order",
            "orders",
            "customer",
            "customers",
            "product",
            "products",
            "category",
            "categories",
            "region",
            "state",
            "states",
            "month",
            "quarter",
            "year",
            "trend",
            "growth",
            "decline",
            "top",
            "bottom",
            "best",
            "worst",
            "average",
            "total",
            "count",
            "sum",
            "compare",
            "comparison",
            "shipped",
            "cancelled",
            "pending",
            "b2b",
            "b2c",
            "amazon",
            "sku",
            "asin",
            "kurta",
            "saree",
            "blouse",
            "western",
            "dress",
            "ethnic",
            "set",
            "fulfillment",
            "fulfilment",
            "merchant",
            "expedited",
            "standard",
            "amount",
            "quantity",
            "price",
            "unit",
        ]

        # Non-English detection (common non-ASCII scripts)
        self._non_english_re = re.compile(
            r"[\u0900-\u097F]|"  # Devanagari
            r"[\u0600-\u06FF]|"  # Arabic
            r"[\u4E00-\u9FFF]|"  # CJK
            r"[\u3040-\u309F]|"  # Hiragana
            r"[\uAC00-\uD7AF]",  # Korean
        )

    def handle(self, question: str) -> EdgeCaseResult:
        """Main entry point: handle edge cases in a question."""
        question_lower = question.lower().strip()

        # ── Rate limiting ──
        if self.rate_limiter.check():
            logger.warning("Rate limit exceeded: %d requests in window", self.rate_limiter.current_rate)
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="rate_limited",
                message="You're sending queries quite fast. Please wait a moment before your next question to ensure accurate results.",
                suggestions=["Take a moment, then try your question again"],
                modified_question=None,
                requires_clarification=True,
                metadata={"rate": self.rate_limiter.current_rate},
            )

        # ── Empty / whitespace-only ──
        if not question_lower or not question_lower.strip():
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="empty_query",
                message="It looks like you submitted an empty question. What would you like to know about your retail data?",
                suggestions=[
                    "What is the total revenue?",
                    "Show me the top 5 categories by sales",
                    "What is the cancellation rate?",
                ],
                modified_question=None,
                requires_clarification=True,
            )

        if re.fullmatch(
            r"(hi|hello|hey|thanks?|great|hola|howdy|awesome|perfect|greetings)[!?.]*", question_lower
        ):
            return EdgeCaseResult(False, None, None, [], question, False)

        # ── Too short ──
        if len(question_lower) < 3:
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="too_short",
                message="Please provide a more detailed question about your retail data.",
                suggestions=["Show me total revenue", "What are the top selling categories?"],
                modified_question=None,
                requires_clarification=True,
            )

        # ── Single-word query ──
        words = question_lower.split()
        if len(words) == 1 and len(question_lower) >= 3:
            word = words[0].strip("?!.")
            suggestions_map = {
                "revenue": "What is the total revenue?",
                "sales": "What are total sales by category?",
                "profit": "What is the total profit?",
                "orders": "How many orders were placed in total?",
                "categories": "What are the top categories by revenue?",
                "states": "Which states have the most orders?",
                "cancellations": "What is the cancellation rate?",
            }
            suggestion = suggestions_map.get(word, f"What is the total {word}?")
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="single_word",
                message="Could you elaborate? A single word isn't enough for accurate analysis.",
                suggestions=[
                    suggestion,
                    "Show me total revenue by category",
                    "What are the top 5 states by sales?",
                ],
                modified_question=None,
                requires_clarification=True,
            )

        # ── Multi-language detection ──
        if self._non_english_re.search(question):
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="non_english",
                message="I work best with English queries. Please rephrase your question in English so I can provide accurate analytics.",
                suggestions=[
                    "What is the total revenue?",
                    "Show top categories by sales",
                    "Compare B2B vs B2C orders",
                ],
                modified_question=None,
                requires_clarification=True,
            )

        # ── Out of scope ──
        out_of_scope = self._check_out_of_scope(question_lower)
        if out_of_scope:
            return out_of_scope

        # ── Ambiguity ──
        ambiguity = self._check_ambiguity(question_lower)
        if ambiguity:
            return ambiguity

        # ── Date range ──
        date_result = self._check_date_range(question_lower)
        if date_result:
            return date_result

        # ── Complexity ──
        complexity = self._check_complexity(question_lower)
        if complexity:
            return complexity

        # ── No edge case ──
        return EdgeCaseResult(
            is_edge_case=False,
            edge_case_type=None,
            message=None,
            suggestions=[],
            modified_question=question,
            requires_clarification=False,
        )

    # ──────────────────────────────────────────────
    # Check methods
    # ──────────────────────────────────────────────

    def _check_out_of_scope(self, question: str) -> Optional[EdgeCaseResult]:
        """Check if question is out of scope for retail analytics."""
        for pattern in self.out_of_scope_patterns:
            if re.search(pattern, question, re.IGNORECASE):
                return EdgeCaseResult(
                    is_edge_case=True,
                    edge_case_type="out_of_scope",
                    message="I specialize in retail analytics and can help with sales, revenue, product, order, and customer data analysis.",
                    suggestions=[
                        "What was the total revenue?",
                        "Which categories have the highest sales?",
                        "Show me the order trends by state",
                        "What is the cancellation rate?",
                    ],
                    modified_question=None,
                    requires_clarification=True,
                )

        if re.search(r"\b(you|your|help|same|those)\b", question):
            return None
        # Check if any retail keyword is present
        has_retail_context = any(kw in question for kw in self.retail_keywords)
        if not has_retail_context and len(question) > 25:
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="unclear_intent",
                message="I'm not sure how this relates to retail data. Could you rephrase to focus on sales, orders, or products?",
                suggestions=[
                    "Show total sales",
                    "Compare revenue by category",
                    "What are the top states by orders?",
                ],
                modified_question=None,
                requires_clarification=True,
            )

        return None

    def _check_ambiguity(self, question: str) -> Optional[EdgeCaseResult]:
        """Check for ambiguous queries that need clarification."""
        ambiguous_patterns = [
            (
                r"^(show|get|display|list)(\s+me)?(\s+the)?\s*(data|info|information)?\s*$",
                "What specific data would you like to see?",
                ["Total revenue by month", "Top 10 products by sales", "Orders by state"],
            ),
            (
                r"^(how much|what)\??\s*$",
                "Could you specify what metric you're interested in?",
                ["How much revenue in total?", "What is the average order value?"],
            ),
            (
                r"^(compare|comparison)\s*$",
                "What would you like to compare?",
                ["Compare B2B vs B2C sales", "Compare revenue by quarter", "Compare top categories"],
            ),
        ]

        for pattern, message, suggestions in ambiguous_patterns:
            if re.search(pattern, question, re.IGNORECASE):
                return EdgeCaseResult(
                    is_edge_case=True,
                    edge_case_type="ambiguous",
                    message=message,
                    suggestions=suggestions,
                    modified_question=None,
                    requires_clarification=True,
                )

        return None

    def _check_date_range(self, question: str) -> Optional[EdgeCaseResult]:
        """Check if requested date range is available in data."""
        year_pattern = re.compile(r"\b(20\d{2})\b")
        # Four-digit INR amounts and count thresholds can look like calendar years.
        threshold = re.compile(
            r"(?:₹|\brs\.?|\binr|\brupees?|[<>]=?|\b(?:above|below|over|under|"
            r"at least|at most|more than|less than|greater than|exceeding|top|bottom))\s*$",
            re.IGNORECASE,
        )
        years = []
        for match in year_pattern.finditer(question):
            if threshold.search(question[: match.start()]) or re.match(
                r"\s*(?:inr\b|rupees?\b|rs\b|₹)", question[match.end() :], re.I
            ):
                continue
            years.append(int(match.group()))

        available_range = self._get_date_range()
        if not available_range:
            return None

        min_year, max_year = available_range

        for year in years:
            if year < min_year or year > max_year:
                return EdgeCaseResult(
                    is_edge_case=True,
                    edge_case_type="date_out_of_range",
                    message=f"Data is available from {min_year} to {max_year}. Year {year} is outside this range.",
                    suggestions=[
                        f"Show revenue for {max_year}",
                        f"Compare {min_year} and {max_year}",
                        f"Monthly trend in {max_year}",
                    ],
                    modified_question=None,
                    requires_clarification=True,
                )

        # future date patterns
        future_patterns = [
            r"\b(next|upcoming|future|will be|forecast|predict)\b",
        ]
        for pattern in future_patterns:
            if re.search(pattern, question, re.IGNORECASE):
                return EdgeCaseResult(
                    is_edge_case=True,
                    edge_case_type="future_prediction",
                    message="I analyze historical data only, not future predictions. I can show trends to support your planning.",
                    suggestions=[
                        "Show me the revenue trend over time",
                        "What is the month-over-month growth rate?",
                        "Which categories are growing fastest?",
                    ],
                    modified_question=None,
                    requires_clarification=True,
                )

        return None

    def _check_complexity(self, question: str) -> Optional[EdgeCaseResult]:
        """Check for overly complex queries that should be broken down."""
        conjunction_count = len(re.findall(r"\b(and|or|but|also|as well as|together with)\b", question))
        metric_keywords = [
            "revenue",
            "profit",
            "sales",
            "orders",
            "quantity",
            "average",
            "count",
            "rate",
        ]
        metric_count = sum(1 for m in metric_keywords if m in question)
        dimension_keywords = ["state", "category", "month", "quarter", "year", "product", "customer"]
        dimension_count = sum(1 for d in dimension_keywords if d in question)

        if conjunction_count >= 3 or (metric_count >= 3 and dimension_count >= 2):
            return EdgeCaseResult(
                is_edge_case=True,
                edge_case_type="complex_query",
                message="This is a complex query. Let me break it down for more accurate results.",
                suggestions=[
                    "Try asking one question at a time",
                    "Start with: What is the total revenue?",
                    "Then: How does it break down by category?",
                ],
                modified_question=question,  # Still attempt it
                requires_clarification=False,
            )

        return None

    # ──────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────

    def _get_date_range(self):
        return self.data_layer.year_range if self.data_layer else None


def get_edge_case_handler(data_layer=None):
    return EdgeCaseHandler(data_layer)
