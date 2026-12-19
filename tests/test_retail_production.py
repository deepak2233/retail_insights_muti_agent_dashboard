"""Offline release checks using a fresh, two-row database and local model doubles."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TOTAL = "SELECT SUM(revenue) AS total_revenue FROM sales"
QUESTION = "What is the total revenue?"


def test_basic_aggregate_reaches_response(scenario):
    s = scenario
    result = s.run(QUESTION)
    assert result["sql_query"] == TOTAL
    assert len(s.responses) == 1 and "300" in s.responses[0]
    assert "300" in result["answer"]


def test_no_context_from_another_streamlit_session(scenario):
    from streamlit.testing.v1 import AppTest

    def session():
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.radio[0].set_value("AI Assistant").run()
        assert not app.exception and app.chat_input
        return app

    s = scenario
    a, b = session(), session()
    assert a.session_state["data_layer"] is not b.session_state["data_layer"]
    assert a.session_state["orchestrator"].memory is not b.session_state["orchestrator"].memory
    marker = "synthetic-answer-from-session-A"
    s.text = marker
    a.chat_input[0].set_value(QUESTION).run()
    assert not a.exception and marker in a.session_state["messages"][-1]["content"]
    s.prompts.clear()
    s.sql, s.text = "SELECT COUNT(*) AS orders FROM sales", "Two orders."
    b.chat_input[0].set_value("And how many orders do we have?").run()
    assert not b.exception and s.prompts
    assert all(marker not in p for p in s.prompts), "Session A reached the SQL prompt for B"


def test_capability_question_skips_sql(scenario):
    s = scenario
    result = s.run("What can you do?")
    assert result["sql_query"] is None and not s.prompts


def test_repeated_request_skips_models(scenario):
    s = scenario
    first = s.run(QUESTION)
    s.prompts.clear()
    s.responses.clear()
    second = s.run(QUESTION)
    assert second["answer"] == first["answer"]
    assert not s.prompts and not s.responses, "A repeated question invoked the models again"


def test_first_query_uses_existing_sql_check(scenario, monkeypatch):
    s = scenario
    events = []
    original = s.orch.query_agent._validate_sql_syntax
    execute = s.data.execute_query

    def validate(sql):
        events.append(("check", sql))
        return original(sql)

    def run_sql(sql):
        events.append(("execute", sql))
        return execute(sql)

    monkeypatch.setattr(s.orch.query_agent, "_validate_sql_syntax", validate)
    monkeypatch.setattr(s.data, "execute_query", run_sql)
    s.run(QUESTION)
    assert [e for e, sql in events if sql == TOTAL][:2] == ["check", "execute"]


def test_provider_timeout_does_not_run_unrelated_sql(scenario, monkeypatch):
    s = scenario
    spy = Mock(wraps=s.data.execute_query)
    monkeypatch.setattr(s.data, "execute_query", spy)
    s.timeout = True
    result = s.run(QUESTION)
    assert not spy.called and not s.responses and not result["sql_query"]


def test_invalid_column_stops_within_retry_budget(scenario, monkeypatch):
    s = scenario
    s.sql = "SELECT SUM(unknown_measure) AS total_revenue FROM sales"
    invoke = s.orch.graph.invoke
    monkeypatch.setattr(
        s.orch.graph, "invoke", lambda state, **kwargs: invoke(state, config={"recursion_limit": 20})
    )
    result = s.run(QUESTION)
    # Allow a first call plus the configured number of retries.
    assert 0 < len(s.prompts) <= 1 + s.orch.max_retries
    assert "recursion limit" not in result["answer"].lower()


def test_category_chart_survives_graph(scenario):
    s = scenario
    s.sql = "SELECT category, SUM(revenue) AS revenue FROM sales GROUP BY category"
    s.text = "Top 100, Set 200."
    result = s.run("Show me revenue by category")
    assert result["chart_data"] and result["chart_data"].get("figure") is not None


@pytest.mark.parametrize("size", [20, 21])
def test_numeric_result_formatting(scenario, size):
    frame = pd.DataFrame({"region": [f"r{i}" for i in range(size)], "revenue": range(size)})
    summary = scenario.orch.response_agent._format_results({"dataframe": frame})
    assert str(size) in summary


def test_failed_load_keeps_last_good_dataset(scenario):
    s = scenario
    assert s.data.load_file(str(s.csv.with_name("absent.csv"))) is False
    assert s.data.execute_query(TOTAL).iloc[0, 0] == 300


def test_benchmark_rejects_non_answers(scenario):
    result = scenario.orch.evaluation.run_benchmark(lambda _: "I do not know.")
    assert result["passed"] == 0, "Abstaining on all six answerable cases must score zero"


def test_evaluator_matches_its_own_reference_questions(scenario):
    evaluator = scenario.orch.evaluation
    cases = evaluator.query_evaluator.test_cases
    wrong = [c.question for c in cases if evaluator._find_matching_test_case(c.question) != c]
    assert not wrong, f"Questions assigned to unrelated references: {wrong}"


def test_invented_revenue_is_withheld(scenario):
    s = scenario
    s.text = "Total revenue is 999999."
    result = s.run(QUESTION)
    assert s.data.execute_query(TOTAL).iloc[0, 0] == 300
    assert "999999" not in result["answer"].replace(",", ""), "Unsupported total published"


def test_date_range_follows_the_active_dataset(scenario):
    s = scenario
    frame = pd.read_csv(s.csv)
    frame["date"] = "2025-11-15"
    frame["year"], frame["month"], frame["quarter"] = 2025, 11, 4
    replacement = s.csv.with_name("new_orders.csv")
    frame.to_csv(replacement, index=False)
    assert s.data.load_file(str(replacement))
    assert s.data.get_summary_stats()["overall"]["date_range"].startswith("2025")
    s.sql = TOTAL + " WHERE year = 2025"
    result = s.run("What was revenue in 2025?")
    assert "outside this range" not in result["answer"] and "300" in result["answer"]


def test_order_line_feed_preserves_distinct_skus(scenario):
    # Proposed contract for line-level input. If the product requires one row
    # per order, reject this feed explicitly and replace this assertion.
    from utils.data_ingestion import DataIngestionPipeline

    frame = pd.DataFrame(
        {
            "order_id": ["ord-101", "ord-101"],
            "sku": ["sku-one", "sku-two"],
            "date": pd.to_datetime(["2022-04-30"] * 2),
            "amount": [100, 200],
            "revenue": [100, 200],
            "quantity": [1, 1],
        }
    )
    clean = DataIngestionPipeline()._data_quality_checks(frame)
    assert clean.revenue.sum() == 300, "Distinct order lines lost during deduplication"
