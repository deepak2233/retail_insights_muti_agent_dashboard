"""Session-scoped retail analytics and chat."""

import logging
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from agents.orchestrator import get_orchestrator
from config import get_secret, settings
from utils.access import Access, authorize
from utils.dashboard_ui import apply_theme, render_overview
from utils.data_layer import REQUIRED, get_data_layer, read_upload, revenue_note
from utils.llm_utils import ProviderConfigurationError, configured_provider

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Retail Insights AI", page_icon="📊", layout="wide", initial_sidebar_state="auto"
)

apply_theme()


def reset_session():
    data = st.session_state.get("data_layer")
    if data is not None:
        data.close()
    st.session_state.clear()


def session_access():
    if str(get_secret("AUTH_REQUIRED", settings.auth_required)).lower() in ("false", "0"):
        return Access("local", True)
    if not getattr(st.user, "is_logged_in", False):
        st.info("Sign in to view this sales dashboard.")
        if st.button("Sign in"):
            st.login()
        st.stop()
    if st.sidebar.button("Sign out"):
        reset_session()
        st.logout()
        st.stop()
    access = authorize(
        st.user.to_dict(),
        get_secret("ALLOWED_EMAILS", settings.allowed_emails),
        get_secret("UPLOAD_EMAILS", settings.upload_emails),
    )
    if access is None:
        reset_session()
        st.error("Your account does not have access to this dashboard.")
        st.stop()
    return access


def init_session(access):
    if st.session_state.get("access") != access:
        reset_session()
    st.session_state.access = access
    if "data_layer" not in st.session_state:
        st.session_state.data_layer = get_data_layer()
    data = st.session_state.data_layer
    st.session_state.initialized = bool(data.version)
    if "orchestrator" not in st.session_state:
        st.session_state.orchestrator = None
        try:
            st.session_state.orchestrator = get_orchestrator(data_layer=data)
            st.session_state.pop("assistant_issue", None)
        except ProviderConfigurationError as exc:
            st.session_state.assistant_issue = {
                "Unsupported model provider.": "Check LLM_PROVIDER in Streamlit Secrets.",
                "The selected model provider requires a server-side key.": "The server needs a provider API key. For OpenRouter, set OPENROUTER_API_KEY in Streamlit Secrets.",
                "Set OPENROUTER_MODEL to the approved model identifier.": "Set OPENROUTER_MODEL in Streamlit Secrets.",
            }.get(str(exc), "Check the server model settings.")
        except Exception as exc:
            logging.getLogger(__name__).error("Assistant startup failed (%s)", type(exc).__name__)
            st.session_state.assistant_issue = "Assistant startup failed. Check the server logs."
    st.session_state.setdefault(
        "messages",
        [
            {
                "role": "assistant",
                "content": "Ask about revenue, returns or order trends.",
                "time": datetime.now().strftime("%H:%M"),
            }
        ],
    )
    st.session_state.setdefault("pending_question", "")


def clear_conversation():
    st.session_state.messages = []
    st.session_state.pending_question = ""
    if st.session_state.orchestrator:
        st.session_state.orchestrator.clear_memory()


def render_ai_chat():
    st.caption("Ask about sales, products, locations and order trends across the active snapshot.")
    orch = st.session_state.orchestrator
    if not st.session_state.initialized:
        return
    if not orch:
        with st.container(border=True):
            st.subheader("AI chat is offline")
            st.write(
                st.session_state.get("assistant_issue", "Retry to check the server model settings.")
            )
            st.caption("Never paste a key into chat. Only the app administrator should configure it.")
            if st.button("Retry connection"):
                del st.session_state["orchestrator"]
                st.rerun()
        st.subheader("Quick answers")
        st.caption(
            "Calculated directly from the full sales snapshot. No model or attached reports are used."
        )
        choice = st.radio(
            "Question", ["Total revenue", "Leading states", "Cancellations"], horizontal=True
        )
        stats = st.session_state.data_layer.get_summary_stats()
        totals = stats["overall"]
        with st.chat_message("assistant"):
            if choice == "Total revenue":
                st.text(
                    f"Reported revenue was ₹{totals['total_revenue']:,.2f} for {totals['date_range']}."
                )
            elif choice == "Leading states":
                for row in stats["top_states"][:5]:
                    st.text(f"{row['state']} · ₹{row['revenue']:,.2f}")
            else:
                count = totals["cancelled_orders"]
                orders = totals["total_orders"]
                st.text(
                    f"{count:,} of {orders:,} distinct orders had cancellations ({count / orders:.1%})."
                    if orders
                    else "No orders in this snapshot."
                )
        return
    st.caption(
        "The selected provider receives your question, aggregate results and any attached report. "
        "Review the SQL and database values before using an answer."
    )
    if st.button("Clear chat", icon=":material/delete_sweep:"):
        clear_conversation()
        st.rerun()
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.text(message["content"])
            if message.get("chart"):
                st.plotly_chart(message["chart"]["figure"], width="stretch", key=f"chart_{i}")
            if message.get("sql_query"):
                with st.expander("Inspect generated SQL"):
                    st.code(message["sql_query"], language="sql")
            if "pipeline_flags" in message:
                flags = message["pipeline_flags"]
                labels = [
                    flags.get("intent", "error"),
                    f"{message['timings']['total_ms']:.0f} ms",
                    f"{flags.get('attempts', 0)} planning attempts",
                ]
                if flags.get("cache_hit"):
                    labels.append("cached")
                if flags.get("grounding_fallback"):
                    labels.append("database only")
                with st.expander("Execution details"):
                    st.caption(" · ".join(labels))
                    st.json(message["timings"], expanded=False)

    st.caption("Suggested questions")
    questions = {
        "Total revenue": "What is the total revenue?",
        "Leading states": "Top 5 states by revenue",
        "Cancellations": "What is the cancellation rate?",
    }
    for cell, (label, question) in zip(st.columns(3), questions.items()):
        if cell.button(label, width="stretch"):
            st.session_state.pending_question = question
    prompt = st.chat_input("Ask a question about this dataset", max_chars=500)
    suggested = st.session_state.pop("pending_question", "")
    prompt = prompt or suggested
    if prompt:
        with st.chat_message("user"):
            st.text(prompt)
        with st.spinner("Planning and checking sales data...", show_time=True):
            result = orch.process_query_with_metadata(prompt, st.session_state.get("report_content"))
        st.session_state.messages.extend(
            [
                {"role": "user", "content": prompt},
                {
                    "role": "assistant",
                    "content": result["answer"],
                    "sql_query": result["sql_query"],
                    "timings": result["timings"],
                    "pipeline_flags": result["pipeline_flags"],
                    "chart": result["chart_data"],
                },
            ]
        )
        st.session_state.messages = st.session_state.messages[-40:]
        st.rerun()


def render_analytics():
    if st.session_state.initialized:
        render_overview(
            st.session_state.data_layer,
            raw_preview=settings.enable_raw_preview and st.session_state.access.can_upload,
        )


def render_data_upload():
    if not st.session_state.access.can_upload:
        st.error("Your account cannot replace datasets or attach reports.")
        return
    st.subheader("Replace this session’s dataset")
    st.write("Required fields include " + ", ".join(sorted(REQUIRED)) + ".")
    st.caption(
        f"CSV, XLSX or JSON records. Up to {settings.max_upload_mb} MB and 200,000 rows. "
        "Use INR, ISO dates and zero revenue for cancelled lines."
    )
    st.download_button(
        "Download CSV example",
        "order_id,date,status,category,state,quantity,amount,revenue,is_b2b\n"
        "A1,2025-01-02,Shipped,Books,Delhi,2,600,600,false\n"
        "A2,2025-01-03,Cancelled,Books,Delhi,1,300,0,true\n",
        file_name="sales_example.csv",
        mime="text/csv",
    )
    upload = st.file_uploader("Sales dataset", type=["csv", "xlsx", "json"])
    if upload and st.button("Validate and replace", type="primary"):
        try:
            frame = read_upload(upload.getvalue(), Path(upload.name).suffix.lower())
            loaded = st.session_state.data_layer.load_frame(frame)
        except Exception:
            loaded = False
        if loaded:
            clear_conversation()
            st.session_state.pop("report_content", None)
            st.session_state.notice = "The new sales snapshot is active in this session."
            st.rerun()
        else:
            st.error(
                "The file failed validation. Check the schema, dates, amounts, currency and size. "
                "The previous snapshot is unchanged."
            )

    st.subheader("Optional business report")
    st.caption(
        f"UTF-8 text up to {settings.max_context_length:,} characters. Attaching a report sends its "
        "text to the configured provider on subsequent analytics questions."
    )
    report = st.file_uploader("Report text", type=["txt"])
    if report and st.button("Attach to this conversation"):
        try:
            if report.size > 4 * settings.max_context_length:
                raise ValueError
            text = report.getvalue().decode("utf-8-sig").strip()
            if not 0 < len(text) <= settings.max_context_length:
                raise ValueError
            st.session_state.report_content = text
            clear_conversation()
            st.rerun()
        except ValueError:
            st.error("Use a nonempty UTF-8 report within the character limit.")
    if st.session_state.get("report_content") and st.button("Remove attached report"):
        del st.session_state.report_content
        clear_conversation()
        st.rerun()


def render_evaluation_dashboard():
    st.subheader("Session diagnostics")
    orch = st.session_state.orchestrator
    if not orch:
        st.info("Chat requires a configured provider.")
        return
    stats = orch.get_evaluation_summary()
    cols = st.columns(3)
    cols[0].metric("Analytical responses", stats["total_evaluations"])
    cols[1].metric("Narratives with numbers", stats["numeric_evaluations"])
    score = stats["numeric_support"]
    cols[2].metric("Supported numbers", f"{score:.0%}" if score is not None else "N/A")
    st.caption(
        "This check compares figures in returned narratives with result cells. It cannot establish "
        "SQL correctness, attribution or business meaning. Database-only responses and cache hits "
        "do not count toward the numeric score."
    )
    timings = orch.get_node_timings()
    if timings:
        st.dataframe(pd.DataFrame.from_dict(timings, orient="index"), width="stretch")
        st.caption("Elapsed milliseconds over the last 200 executions of each node.")
    st.write(
        "The offline benchmark compares query results against six reference queries. "
        "Run the tests on a controlled snapshot before changing models or prompts."
    )


def render_reports():
    st.subheader("Sales report")
    if st.session_state.initialized:
        from agents.orchestrator import snapshot_report

        summary = snapshot_report(st.session_state.data_layer)
        st.text(summary)
        st.download_button("Download report", summary, file_name="sales_report.txt", mime="text/plain")


def render_architecture():
    st.subheader("How an answer is produced")
    st.write(
        "Each browser session owns a DuckDB snapshot, conversation memory and workflow. "
        "Dashboard and report queries run directly on that snapshot."
    )
    st.graphviz_chart("""
        digraph workflow {
          node [shape=box, style=rounded]
          question -> preprocess
          preprocess -> direct [label="clarify or cache"]
          preprocess -> router
          router -> direct [label="other intents"]
          router -> planner [label="analytics"]
          planner -> policy
          policy -> planner [label="bounded correction"]
          policy -> stop [label="budget exhausted"]
          policy -> DuckDB [label="allowed"]
          DuckDB -> validate
          validate -> facts -> narrative -> numbers
          numbers -> results [label="verified"]
          numbers -> table [label="fallback"]
        }
    """)
    st.caption(
        "The planner has up to three attempts. Only aggregate SELECT queries over sales are allowed. "
        "The narrative is optional and the database result remains visible."
    )


def main():
    access = session_access()
    init_session(access)
    data = st.session_state.data_layer
    orch = st.session_state.orchestrator
    pages = {"Analytics": render_analytics, "AI Assistant": render_ai_chat}
    if access.can_upload:
        pages["Data Upload"] = render_data_upload
    pages.update(
        {
            "Architecture": render_architecture,
            "Evaluation": render_evaluation_dashboard,
            "Reports": render_reports,
        }
    )
    with st.sidebar:
        st.markdown("### Retail Insights")
        st.caption("Analytics workspace")
        page = st.radio("Select section", list(pages), label_visibility="collapsed")
        st.divider()
        if data.version:
            totals = data.get_summary_stats()["overall"]
            st.caption(f"{totals['rows']:,} sales lines · {totals['date_range']}")
        if orch:
            st.caption(f"Assistant configured · {configured_provider()}")
            with st.expander("Session performance"):
                stats = orch.memory.get_session_analytics()
                st.write(f"Cache hits · {stats['cache']['hits']}")
                st.write(f"p95 latency · {stats['p95_latency_ms']:.0f} ms")
                st.write(f"Errors · {stats['errors']}")
                st.write(
                    "Query provider paused"
                    if orch.circuit_breaker.is_open
                    else "Query provider enabled"
                )
        else:
            st.caption("Offline dashboard · no model connection")
        if st.session_state.get("report_content"):
            st.info("Report attached")
        if st.button("Reset session", width="stretch"):
            reset_session()
            st.rerun()
    titles = {
        "Analytics": (
            "Sales overview",
            "Track revenue, orders and performance across your retail dataset.",
        ),
        "AI Assistant": (
            "AI Assistant",
            "Explore the active sales snapshot with the analytical workflow.",
        ),
        "Data Upload": ("Data management", "Validate and replace your private session snapshot."),
        "Architecture": (
            "Workflow architecture",
            "Trace the path from a question to an analytical result.",
        ),
        "Evaluation": (
            "Quality & diagnostics",
            "Inspect observed checks and timings for this session.",
        ),
        "Reports": ("Reports", "Generate a summary from the full active sales snapshot."),
    }
    title, subtitle = titles[page]
    st.title(title)
    st.caption(subtitle)
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    if not data.version:
        st.warning(
            "No valid sales dataset is loaded. Check the server data path or upload a compatible file."
        )
    if data.excluded_rows:
        st.caption(f"Excluded {data.excluded_rows:,} international sales lines from this INR snapshot.")
    if data.version and page == "AI Assistant":
        note = revenue_note(data.get_summary_stats()["overall"])
        if note:
            st.warning(note)

    pages[page]()


if __name__ == "__main__":
    main()
