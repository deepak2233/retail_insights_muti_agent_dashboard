"""Network-free test data and local model clients."""

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

TOTAL = "SELECT SUM(revenue) AS total_revenue FROM sales"


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    import json
    import socket

    def offline(*args, **kwargs):
        raise AssertionError("Offline test tried to open a network connection")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket.socket, "connect_ex", offline)
    for key in ("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2"):
        monkeypatch.setenv(key, "false")
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("GOOGLE_API_KEY", "offline-test-placeholder")
    monkeypatch.setenv("AUTH_REQUIRED", "false")
    csv = tmp_path / "orders.csv"
    csv.write_text(
        "order_id,date,status,fulfilment,year,month,quarter,category,quantity,state,"
        "revenue,amount,estimated_profit,is_b2b,is_cancelled\n"
        "s1,2021-04-30,Shipped,Amazon,2021,4,2,Top,1,Maharashtra,100,100,30,false,false\n"
        "s2,2022-04-30,Shipped,Amazon,2022,4,2,Set,1,Karnataka,200,200,60,true,false\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("DATA_PATH", str(csv))
    from agents import orchestrator, query_agent, response_agent, router_agent
    from utils import data_layer

    monkeypatch.setattr(data_layer.settings, "data_path", str(csv))

    s = SimpleNamespace(
        sql=TOTAL, text="Total revenue is 300.", timeout=False, prompts=[], responses=[], csv=csv
    )

    def make_sql(prompt):
        s.prompts.append(prompt.to_string())
        if s.timeout:
            raise TimeoutError("simulated provider timeout")
        return AIMessage(
            content=json.dumps(
                dict(intent_type="aggregation", entities={}, sql_query=s.sql, explanation="fixture")
            )
        )

    def answer(prompt):
        s.responses.append(prompt.to_string())
        return AIMessage(content=s.text)

    def route(prompt):
        return AIMessage(
            content=json.dumps(
                dict(
                    intent="analytics",
                    confidence=0.95,
                    reasoning="fixture",
                    response_if_not_analytics="",
                )
            )
        )

    for module, stub in [(query_agent, make_sql), (response_agent, answer), (router_agent, route)]:
        monkeypatch.setattr(module, "get_llm", lambda *a, fn=stub, **kw: RunnableLambda(fn))

    s.orch = orchestrator.get_orchestrator()
    s.data = s.orch.data_layer
    s.run = s.orch.process_query_with_metadata
    try:
        yield s
    finally:
        s.data.close()
