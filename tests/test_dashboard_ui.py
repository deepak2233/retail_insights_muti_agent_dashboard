"""Dashboard filter scope and private OpenRouter configuration."""

from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
from streamlit.testing.v1 import AppTest

from utils import llm_utils

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_filters_preserve_full_snapshot(scenario):
    data = scenario.data
    full = data.get_summary_stats()
    scoped = data.get_summary_stats(
        start_date=date(2022, 4, 30), end_date=date(2022, 4, 30), category="Set", state="KARNATAKA"
    )
    assert scoped["overall"]["total_revenue"] == 200
    assert scoped["top_states"][0]["state"] == "KARNATAKA"
    assert scoped["by_category"][0]["category"] == "Set"
    assert data.get_summary_stats() == full
    assert data.get_summary_stats(category="Set' OR 1=1 --")["overall"]["rows"] == 0


def test_filter_no_results(scenario):
    data = scenario.data
    stats = data.get_summary_stats(category="No such category")
    assert stats["overall"]["total_orders"] == 0
    assert stats["overall"]["total_revenue"] == 0
    assert not stats["monthly_trend"]


def test_overview_landing_and_filter(scenario):
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert app.radio[0].value == "Analytics"
    assert not app.exception and not app.error
    assert any(m.label == "Distinct orders" and m.value == "2" for m in app.metric)
    next(w for w in app.selectbox if w.label == "Category").set_value("Set").run()
    assert not app.exception and not app.error
    assert any(m.label == "Distinct orders" and m.value == "1" for m in app.metric)


def test_openrouter_uses_server_key_only(monkeypatch):
    from config import get_secret

    for k in ("LLM_PROVIDER", "OPENROUTER_API_KEY", "OPENROUTER_MODEL"):
        monkeypatch.delenv(k, raising=False)
    secret = "offline-test-key"
    with patch(
        "streamlit.secrets",
        {
            "OPENROUTER_API_KEY": secret,
            "OPENROUTER_MODEL": "test/model",
            "OPENAI_BASE_URL": "https://example.invalid",
        },
    ):
        assert get_secret("OPENROUTER_API_KEY") == secret
        assert llm_utils.configured_provider() == "openrouter"
        with patch("langchain_openai.ChatOpenAI") as client:
            llm_utils.get_llm()
            kwargs = client.call_args.kwargs
            assert kwargs["api_key"] == secret
            assert kwargs["base_url"] == "https://openrouter.ai/api/v1"
            assert kwargs["model"] == "test/model"
            assert kwargs["max_retries"] == 0


def test_openrouter_missing_model_does_not_call_provider(monkeypatch):
    secrets = {"LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": "offline-key"}
    monkeypatch.setattr(llm_utils, "get_secret", lambda key, default=None: secrets.get(key, default))
    with patch("langchain_openai.ChatOpenAI") as client:
        with pytest.raises(ValueError, match="OPENROUTER_MODEL"):
            llm_utils.get_llm()
        client.assert_not_called()


def test_offline_answers_and_recovery(scenario):
    with patch("agents.orchestrator.get_orchestrator", side_effect=RuntimeError("private-detail")):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.sidebar.radio[0].set_value("AI Assistant").run()
        assert not app.exception
        assert "private-detail" not in str(app)
        assert any("₹300.00" in t.value for t in app.text)
        next(w for w in app.radio if w.label == "Question").set_value("Leading states").run()
        assert any("KARNATAKA" in t.value for t in app.text)
        next(w for w in app.radio if w.label == "Question").set_value("Cancellations").run()
        assert any("0 of 2" in t.value for t in app.text)
    next(w for w in app.button if w.label == "Retry connection").click().run()
    assert not app.exception and app.chat_input
    assert "assistant_issue" not in app.session_state


@pytest.mark.parametrize(
    "key,model",
    [
        ("YOUR_ACTUAL_API_KEY", "test/model"),
        ("test-only", "  "),
        ("test-only", "YOUR_SELECTED_MODEL_ID"),
    ],
)
def test_reject_placeholder_config(monkeypatch, key, model):
    secrets = {"LLM_PROVIDER": "openrouter", "OPENROUTER_API_KEY": key, "OPENROUTER_MODEL": model}
    monkeypatch.setattr(llm_utils, "get_secret", secrets.get)
    with pytest.raises(llm_utils.ProviderConfigurationError):
        llm_utils.get_llm()
