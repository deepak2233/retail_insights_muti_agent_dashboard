"""Unit tests exercise the application classes, independent of credentials or files."""

from unittest.mock import Mock

import pandas as pd

from agents.query_agent import AgentState
from agents.validation_agent import ValidationAgent


def test_resolve_simple_query(scenario):
    scenario.sql = "SELECT SUM(revenue) AS revenue FROM sales WHERE year = 2022"
    resolved = scenario.orch.query_agent.resolve_query("What were sales in 2022?")
    assert resolved.sql_query == scenario.sql
    assert "2022" in scenario.prompts[-1]


def test_schema_context(scenario):
    schema = scenario.orch.query_agent.get_schema_context()
    assert all(term in schema for term in ("sales", "revenue", "region", "30%", "2021", "2022"))


def test_extract_data(scenario):
    result = scenario.orch.extraction_agent.extract_data(
        AgentState(query_intent=Mock(sql_query="SELECT COUNT(*) AS n FROM sales"))
    )
    assert result["error"] is None
    assert result["query_result"]["data"] == [{"n": 2}]


def test_summary(scenario):
    summary = scenario.orch.extraction_agent._generate_summary(
        pd.DataFrame({"revenue": [100, 200, 300]})
    )
    assert "3 records" in summary and "revenue" in summary


def test_missing_result_rejected():
    assert not ValidationAgent().validate({"query_result": None})["validation_passed"]


def test_valid_aggregate():
    df = pd.DataFrame({"revenue": [100, 200, 300], "quantity": [1, 2, 3]})
    assert ValidationAgent().validate({"query_result": {"dataframe": df}})["validation_passed"]


def test_data_layer_initialization(scenario):
    assert scenario.data.version == 1
    assert scenario.data.get_summary_stats()["overall"]["total_orders"] == 2


def test_schema_info(scenario):
    assert "revenue" in set(scenario.data.schema_info.column_name)
    assert "customer" not in set(scenario.data.schema_info.column_name)
