"""Session-scoped retail analytics and chat."""

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agents.orchestrator import get_orchestrator
from config import get_secret, settings
from utils.access import Access, authorize
from utils.data_layer import REQUIRED, get_data_layer, read_upload, revenue_note
from utils.llm_utils import configured_provider

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================
st.set_page_config(
    page_title="Retail Insights AI", page_icon="📊", layout="wide", initial_sidebar_state="expanded"
)

# ============================================================================
# MODERN BUSINESS CSS
# ============================================================================
st.markdown(
    """
<style>
    /* Hide Streamlit defaults */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    /* Professional Dark SaaS Theme */
    :root {
        --primary: #818cf8;
        --secondary: #6366f1;
        --bg-main: #0f172a;
        --card-bg: #1e293b;
        --border: #334155;
        --text-main: #e2e8f0;
        --text-muted: #94a3b8;
        --accent-glow: rgba(129, 140, 248, 0.15);
    }

    [data-testid="stAppViewContainer"] {
        background-color: var(--bg-main);
        color: var(--text-main);
    }

    /* Dark Hero Section */
    .hero-section {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        padding: 2rem;
        border-radius: 16px;
        border: 1px solid var(--border);
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #f1f5f9;
        margin: 0;
        background: linear-gradient(135deg, #818cf8, #c084fc);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-subtitle {
        color: var(--text-muted) !important;
    }

    /* KPI Cards - Dark & Modern */
    .kpi-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1.25rem;
        transition: all 0.3s ease;
        box-shadow: 0 2px 8px rgba(0,0,0,0.2);
    }

    .kpi-card:hover {
        transform: translateY(-3px);
        border-color: var(--primary);
        box-shadow: 0 4px 16px var(--accent-glow);
    }

    .kpi-value { color: #f1f5f9; }
    .kpi-label { color: var(--text-muted); }
    .kpi-trend { color: var(--text-muted); font-size: 0.8rem; }
    .trend-up { color: #4ade80; }
    .trend-down { color: #f87171; }

    /* Chat Messages - Dark bubbles */
    .chat-window {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 1.5rem;
        margin-top: 1rem;
    }

    .message-bubble {
        padding: 1rem 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        max-width: 85%;
        line-height: 1.5;
        font-size: 0.95rem;
    }

    .user-message {
        background: var(--primary);
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 2px;
    }

    .ai-message {
        background: #334155;
        color: var(--text-main);
        border: 1px solid var(--border);
        margin-right: auto;
        border-bottom-left-radius: 2px;
    }

    .message-meta {
        font-size: 0.75rem;
        margin-bottom: 0.25rem;
        color: var(--text-muted);
        display: block;
    }

    /* Buttons & Inputs */
    .stButton button {
        border-radius: 8px !important;
        padding: 0.5rem 1.5rem !important;
        font-weight: 600 !important;
    }

    /* Section Headers */
    .section-title {
        color: #f1f5f9 !important;
    }
    .section-desc {
        color: var(--text-muted) !important;
    }

    /* Chart Cards */
    .chart-card {
        background: var(--card-bg);
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .chart-header {
        color: var(--text-muted);
        font-size: 0.9rem;
        font-weight: 600;
        margin-bottom: 0.5rem;
    }

    /* Footer */
    .app-footer {
        margin-top: 3rem;
        padding: 1.5rem;
        text-align: center;
        color: var(--text-muted);
        border-top: 1px solid var(--border);
    }
    .app-footer p { margin: 0.2rem 0; }

    /* Status Pill */
    .status-pill {
        background: rgba(74, 222, 128, 0.15);
        color: #4ade80;
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
    }
    .status-dot {
        width: 8px; height: 8px;
        background: #4ade80;
        border-radius: 50%;
        display: inline-block;
    }

    /* Streamlit widget overrides for dark mode */
    [data-testid="stMetricValue"] { color: #f1f5f9 !important; }
    [data-testid="stMetricLabel"] { color: var(--text-muted) !important; }
    .stTabs [data-baseweb="tab"] { color: var(--text-muted); }
    .stTabs [aria-selected="true"] { color: var(--primary) !important; }
    .stExpander { border-color: var(--border) !important; }

    /* Pipeline Badges */
    .pipeline-badges { display: flex; flex-wrap: wrap; gap: 0.4rem; margin-top: 0.5rem; }
    .badge {
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
    }
    .badge-cache    { background: rgba(74,222,128,0.15); color: #4ade80; }
    .badge-spell    { background: rgba(96,165,250,0.15); color: #60a5fa; }
    .badge-guard    { background: rgba(251,191,36,0.15); color: #fbbf24; }
    .badge-dup      { background: rgba(148,163,184,0.18); color: #94a3b8; }
    .badge-topic    { background: rgba(192,132,252,0.15); color: #c084fc; }
    .badge-circuit  { background: rgba(248,113,113,0.15); color: #f87171; }
    .badge-intent   { background: rgba(129,140,248,0.12); color: #818cf8; }
    .badge-time     { background: rgba(148,163,184,0.10); color: #94a3b8; }
    .badge-entity   { background: rgba(45,212,191,0.15); color: #2dd4bf; }
</style>
""",
    unsafe_allow_html=True,
)

# Custom Sidebar Styling
st.markdown(
    """
<style>
    [data-testid="stSidebar"] {
        background-color: #1e293b;
        border-right: 1px solid #334155;
    }
    [data-testid="stSidebar"] * {
        color: #e2e8f0;
    }
    .st-emotion-cache-16txtl3 {
        padding: 2rem 1rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ============================================================================
# SESSION STATE
# ============================================================================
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
        except Exception:
            st.sidebar.info("Chat unavailable. Check server-side provider configuration.")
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


def render_hero():
    """Render hero header section"""
    col1, col2 = st.columns([5, 1])

    with col1:
        st.markdown(
            """
        <div class="hero-section">
            <h1 class="hero-title">Retail Insights AI</h1>
            <p class="hero-subtitle">Sales performance, trends and questions about your current dataset</p>
        </div>
        """,
            unsafe_allow_html=True,
        )

    with col2:
        if st.session_state.initialized:
            st.markdown(
                """
            <div style="display:flex;justify-content:flex-end;padding-top:1rem;">
                <div class="status-pill">
                    <span class="status-dot"></span>
                    Data loaded
                </div>
            </div>
            """,
                unsafe_allow_html=True,
            )


def render_kpis():
    """Render KPI dashboard cards"""
    if not st.session_state.initialized:
        return

    try:
        stats = st.session_state.data_layer.get_summary_stats()
        o = stats.get("overall", {})

        revenue = o.get("total_revenue", 0)
        orders = o.get("total_orders", 0)
        aov = o.get("avg_order_value", 0)
        cancelled = o.get("cancelled_orders", 0)
        cancel_rate = (cancelled / orders * 100) if orders > 0 else 0

        st.markdown(
            f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-value">₹{revenue:,.2f}</div>
                <div class="kpi-label">Reported Revenue</div>
                <div class="kpi-trend trend-up">Sales Data</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{orders:,}</div>
                <div class="kpi-label">Total Orders</div>
                <div class="kpi-trend trend-up">Distinct IDs</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">₹{aov:,.0f}</div>
                <div class="kpi-label">Gross order value (avg)</div>
                <div class="kpi-trend trend-up">All orders</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-value">{cancel_rate:.1f}%</div>
                <div class="kpi-label">Cancellation Rate</div>
                <div class="kpi-trend trend-down">{cancelled:,} orders</div>
            </div>
        </div>
        """,
            unsafe_allow_html=True,
        )
    except Exception:
        st.error("Unable to compute the dashboard totals.")


def render_ai_chat():
    st.subheader("Ask about sales")
    orch = st.session_state.orchestrator
    if not st.session_state.initialized:
        return
    if not orch:
        st.info(
            "Charts and reports work offline. Configure the selected model on the server to enable chat."
        )
        return
    st.caption(
        "The selected provider receives your question, aggregate results and any attached report. "
        "Review the SQL and database values before using an answer."
    )
    if st.button("Clear chat"):
        clear_conversation()
        st.rerun()
    for i, message in enumerate(st.session_state.messages):
        with st.chat_message(message["role"]):
            st.text(message["content"])
            if message.get("chart"):
                st.plotly_chart(message["chart"]["figure"], width="stretch", key=f"chart_{i}")
            if message.get("sql_query"):
                with st.expander("SQL query"):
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
                st.caption(" · ".join(labels))

    questions = {
        "Total revenue": "What is the total revenue?",
        "Leading states": "Top 5 states by revenue",
        "Cancellations": "What is the cancellation rate?",
    }
    for cell, (label, question) in zip(st.columns(3), questions.items()):
        if cell.button(label, width="stretch"):
            st.session_state.pending_question = question
    prompt = st.chat_input("Ask a question about this dataset", max_chars=500)
    prompt = prompt or st.session_state.pop("pending_question", "")
    if prompt:
        with st.spinner("Checking sales data..."):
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
    """Render analytics dashboard"""
    st.markdown(
        """
    <div class="section-header">
        <div>
            <h2 class="section-title">Analytics Dashboard</h2>
            <p class="section-desc">Visual insights from your retail data</p>
        </div>
    </div>
    """,
        unsafe_allow_html=True,
    )

    if not st.session_state.initialized:
        return

    try:
        stats = st.session_state.data_layer.get_summary_stats()

        # Charts row
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(
                '<div class="chart-card"><div class="chart-header">Top 10 States by Revenue</div>',
                unsafe_allow_html=True,
            )
            if stats.get("top_states"):
                df = pd.DataFrame(stats["top_states"]).head(10)
                fig = px.bar(
                    df, x="state", y="revenue", color="revenue", color_continuous_scale="Viridis"
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    showlegend=False,
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=60),
                    xaxis=dict(tickangle=45, gridcolor="rgba(255,255,255,0.08)"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                )
                st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with col2:
            st.markdown(
                '<div class="chart-card"><div class="chart-header">Revenue by category (top eight)</div>',
                unsafe_allow_html=True,
            )
            if stats.get("by_category"):
                df = pd.DataFrame(stats["by_category"])
                fig = px.pie(
                    df.head(8),
                    values="revenue",
                    names="category",
                    hole=0.45,
                    color_discrete_sequence=px.colors.sequential.Plasma,
                )
                fig.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=350,
                    margin=dict(l=20, r=20, t=20, b=20),
                    legend=dict(orientation="v", yanchor="middle", y=0.5, font=dict(color="#e2e8f0")),
                )
                st.plotly_chart(fig, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        # Row 2: Status and Fulfillment
        col3, col4 = st.columns(2)

        with col3:
            st.markdown(
                '<div class="chart-card"><div class="chart-header">Order Status Distribution</div>',
                unsafe_allow_html=True,
            )
            if stats.get("by_status"):
                df_status = pd.DataFrame(stats["by_status"])
                fig_status = px.bar(
                    df_status,
                    x="status",
                    y="orders",
                    color="status",
                    color_discrete_sequence=px.colors.qualitative.Pastel,
                )
                fig_status.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font_color="#e2e8f0",
                    height=300,
                    margin=dict(l=20, r=20, t=10, b=40),
                    xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                    yaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                )
                st.plotly_chart(fig_status, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        with col4:
            st.markdown(
                '<div class="chart-card"><div class="chart-header">Revenue by customer type</div>',
                unsafe_allow_html=True,
            )
            fulfillment_data = stats["by_fulfillment"]
            df_fill = pd.DataFrame(fulfillment_data)
            fig_fill = px.pie(
                df_fill,
                values="revenue",
                names="method",
                hole=0.4,
                color_discrete_sequence=["#6366f1", "#a855f7"],
            )
            fig_fill.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=300,
                margin=dict(l=20, r=20, t=10, b=10),
                legend=dict(font=dict(color="#e2e8f0")),
            )
            st.plotly_chart(fig_fill, width="stretch")
            st.markdown("</div>", unsafe_allow_html=True)

        # Trend chart
        st.markdown(
            '<div class="chart-card"><div class="chart-header">Revenue and estimated profit (30% of revenue)</div>',
            unsafe_allow_html=True,
        )
        if stats.get("monthly_trend"):
            df = pd.DataFrame(stats["monthly_trend"])
            df["period"] = df["year"].astype(str) + "-" + df["month"].astype(str).str.zfill(2)

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=df["period"],
                    y=df["revenue"],
                    name="Revenue",
                    mode="lines+markers",
                    line=dict(color="#8b5cf6", width=3),
                    fill="tozeroy",
                    fillcolor="rgba(139, 92, 246, 0.2)",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=df["period"],
                    y=df["profit"],
                    name="Estimated profit",
                    mode="lines+markers",
                    line=dict(color="#4ade80", width=3),
                )
            )
            fig.update_layout(
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font_color="#e2e8f0",
                height=280,
                margin=dict(l=20, r=20, t=10, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, font=dict(color="#e2e8f0")),
                xaxis=dict(gridcolor="rgba(255,255,255,0.08)"),
                yaxis=dict(gridcolor="rgba(255,255,255,0.15)"),
            )
            st.plotly_chart(fig, width="stretch")
        st.markdown("</div>", unsafe_allow_html=True)

        # Detailed Tables Section
        st.markdown("### Regional and Category Analysis")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**State Performance**")
            if stats.get("top_states"):
                df = pd.DataFrame(stats["top_states"]).head(10)
                df["revenue"] = df["revenue"].apply(lambda x: f"₹{x:,.0f}")
                df["orders"] = df["orders"].apply(lambda x: f"{x:,}")
                st.dataframe(df, width="stretch", hide_index=True)

        with col2:
            st.markdown("**Category Performance**")
            if stats.get("by_category"):
                df = pd.DataFrame(stats["by_category"])
                df["revenue"] = df["revenue"].apply(lambda x: f"₹{x:,.0f}")
                df["orders"] = df["orders"].apply(lambda x: f"{x:,}")
                st.dataframe(df, width="stretch", hide_index=True)

        if settings.enable_raw_preview and st.session_state.access.can_upload:
            with st.expander("Reporting columns, up to 500 lines"):
                st.dataframe(st.session_state.data_layer.get_raw_data(), width="stretch")
    except Exception:
        st.error("Charts are unavailable for this dataset.")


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
    pages = {"AI Assistant": render_ai_chat, "Analytics": render_analytics}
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
        st.subheader("Retail Insights")
        page = st.radio("Select section", list(pages), label_visibility="collapsed")
        st.divider()
        if data.version:
            totals = data.get_summary_stats()["overall"]
            st.caption(f"{totals['rows']:,} sales lines · {totals['date_range']}")
        if orch:
            st.caption(f"Chat provider · {configured_provider()}")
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
    render_hero()
    if "notice" in st.session_state:
        st.success(st.session_state.pop("notice"))
    if not data.version:
        st.warning(
            "No valid sales dataset is loaded. Check the server data path or upload a compatible file."
        )
    if data.excluded_rows:
        st.info(f"Excluded {data.excluded_rows:,} international rows from this INR snapshot.")
    if data.version and page in {"AI Assistant", "Analytics"}:
        note = revenue_note(data.get_summary_stats()["overall"])
        if note:
            st.warning(note)
    if page == "AI Assistant":
        render_kpis()
    pages[page]()


if __name__ == "__main__":
    main()
