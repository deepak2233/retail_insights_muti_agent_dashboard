"""Native Streamlit components for the retail reporting workspace."""

from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils.data_layer import revenue_note

BLUE = "#2563eb"
TEAL = "#0d9488"
INK = "#172b4d"
MUTED = "#64748b"


def apply_theme():
    # Static CSS only. Native widgets retain their accessible labels and controls.
    st.markdown(
        """
        <style>
        .stMainBlockContainer {max-width: 1440px; padding: 2.5rem 2rem 4rem;}
        [data-testid="stSidebar"] {border-right: 1px solid #dce4ee;}
        [data-testid="stMetric"] {min-height: 94px;}
        [data-testid="stMetricValue"] {font-weight: 650; font-size: clamp(1.25rem, 2vw, 1.9rem);}
        h1 {letter-spacing: -.035em;}
        [data-testid="stVerticalBlockBorderWrapper"] {border-radius: 12px;}
        @media (max-width: 640px) {
            .stMainBlockContainer {padding: 1.25rem 1rem 4rem;}
            [data-testid="stMetricValue"] {font-size: 1.45rem;}
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def money(value):
    return f"₹{value:,.2f}"


def compact_money(value):
    if abs(value) >= 10_000_000:
        return f"₹{value / 10_000_000:,.2f} Cr"
    if abs(value) >= 100_000:
        return f"₹{value / 100_000:,.2f} L"
    return f"₹{value:,.0f}"


def render_metrics(totals):
    order_count = totals["total_orders"]
    cancellations = totals["cancelled_orders"]
    rate = 100 * cancellations / order_count if order_count else 0
    aov = totals["avg_order_value"]
    metrics = [
        ("Reported revenue", compact_money(totals["total_revenue"]), money(totals["total_revenue"])),
        ("Distinct orders", f"{order_count:,}", "Unique order identifiers"),
        (
            "Avg. gross order value",
            money(aov) if order_count else "—",
            "Gross amount ÷ distinct orders",
        ),
        (
            "Cancellation rate",
            f"{rate:.1f}%" if order_count else "—",
            f"{cancellations:,} distinct cancelled orders",
        ),
    ]
    for col, (label, value, detail) in zip(st.columns(4), metrics):
        with col:
            with st.container(border=True):
                st.metric(label, value)
                st.caption(detail)


def draw(fig, key, height=320):
    fig.update_layout(
        height=height,
        margin=dict(l=12, r=20, t=16, b=12),
        font=dict(color=INK, family="Arial", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="white", font_color=INK),
        legend=dict(orientation="h", y=1.12, x=0),
    )
    fig.update_xaxes(gridcolor="#e5eaf1", zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor="#e5eaf1", zeroline=False, automargin=True)
    st.plotly_chart(
        fig, width="stretch", key=key, theme=None, config={"displaylogo": False, "responsive": True}
    )


def filter_scope(data):
    options = data.dashboard_filter_options()
    first, last = map(date.fromisoformat, options["dates"])
    version = data.version
    with st.container(border=True):
        st.markdown("**Filter dashboard**")
        cols = st.columns([2, 1, 1])
        dates = cols[0].date_input(
            "Order date", value=(first, last), min_value=first, max_value=last, key=f"date_{version}"
        )
        category = cols[1].selectbox(
            "Category",
            [None, *options["categories"]],
            format_func=lambda x: x or "All categories",
            key=f"category_{version}",
        )
        state = cols[2].selectbox(
            "Region",
            [None, *options["states"]],
            format_func=lambda x: x or "All regions",
            key=f"state_{version}",
        )
        if len(dates) != 2:
            st.info("Choose both a start and an end date.")
            return None
        st.caption(
            "Filters apply to this dashboard. Chat and downloaded snapshot reports cover the full dataset."
        )
    return {"start_date": dates[0], "end_date": dates[1], "category": category, "state": state}


def render_overview(data, raw_preview=False):
    scope = filter_scope(data)
    if scope is None:
        return
    stats = data.get_summary_stats(**scope)
    totals = stats["overall"]
    render_metrics(totals)
    if not totals["rows"]:
        st.info("No sales match these filters. Try a wider date range or another category.")
        return
    if note := revenue_note(totals):
        with st.expander("Revenue and returns · data quality note"):
            st.warning(note)
    st.caption(f"{totals['rows']:,} sales lines • {totals['date_range']} • INR")
    trend = pd.DataFrame(stats["monthly_trend"])
    trend["period"] = pd.to_datetime(dict(year=trend.year, month=trend.month, day=1))
    left, right = st.columns([3, 2])
    with left:
        with st.container(border=True):
            st.subheader("Revenue over time")
            st.caption("Monthly reported revenue and estimated profit (30%)")
            fig = go.Figure()
            fig.add_scatter(
                x=trend.period,
                y=trend.revenue,
                name="Revenue",
                mode="lines+markers",
                line=dict(color=BLUE, width=3),
                fill="tozeroy",
                fillcolor="rgba(37,99,235,.09)",
                hovertemplate="%{x|%b %Y}<br>₹%{y:,.2f}<extra></extra>",
            )
            fig.add_scatter(
                x=trend.period,
                y=trend.profit,
                name="Est. profit",
                mode="lines+markers",
                line=dict(color=TEAL, width=2, dash="dash"),
                hovertemplate="%{x|%b %Y}<br>₹%{y:,.2f}<extra></extra>",
            )
            fig.update_yaxes(tickprefix="₹")
            draw(fig, "monthly")
    with right:
        with st.container(border=True):
            st.subheader("Category performance")
            st.caption("Top eight categories by reported revenue")
            categories = pd.DataFrame(stats["by_category"]).head(8).sort_values("revenue")
            fig = px.bar(
                categories,
                x="revenue",
                y="category",
                orientation="h",
                color_discrete_sequence=[BLUE],
                labels={"revenue": "Revenue (INR)", "category": ""},
            )
            fig.update_traces(hovertemplate="%{y}<br>₹%{x:,.2f}<extra></extra>")
            fig.update_xaxes(tickprefix="₹")
            draw(fig, "category")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.subheader("Leading regions")
            states = pd.DataFrame(stats["top_states"]).sort_values("revenue")
            fig = px.bar(
                states,
                x="revenue",
                y="state",
                orientation="h",
                color_discrete_sequence=[TEAL],
                labels={"revenue": "Revenue (INR)", "state": ""},
            )
            fig.update_traces(hovertemplate="%{y}<br>₹%{x:,.2f}<extra></extra>")
            fig.update_xaxes(tickprefix="₹")
            draw(fig, "regions", 360)
    with right:
        with st.container(border=True):
            st.subheader("Order status")
            st.caption("Distinct orders per status; one order may appear in several statuses.")
            statuses = pd.DataFrame(stats["by_status"]).head(10).sort_values("orders")
            fig = px.bar(
                statuses,
                x="orders",
                y="status",
                orientation="h",
                color_discrete_sequence=[BLUE],
                labels={"orders": "Distinct orders", "status": ""},
            )
            draw(fig, "status", 336)
    with st.container(border=True):
        st.subheader("Customer type")
        customer = pd.DataFrame(stats["by_fulfillment"])
        cols = st.columns(len(customer))
        for col, row in zip(cols, customer.itertuples()):
            col.metric(row.method, compact_money(row.revenue))
    st.subheader("Reporting tables")
    tab1, tab2 = st.tabs(["Regions", "Categories"])
    for tab, key in [(tab1, "top_states"), (tab2, "by_category")]:
        with tab:
            frame = pd.DataFrame(stats[key])
            st.dataframe(
                frame,
                width="stretch",
                hide_index=True,
                column_config={
                    "revenue": st.column_config.NumberColumn("Reported revenue (INR)", format="₹%.2f"),
                    "orders": st.column_config.NumberColumn("Distinct orders", format="%d"),
                },
            )
    if raw_preview:
        with st.expander("Full snapshot reporting columns (up to 500 lines)"):
            st.dataframe(data.get_raw_data(), width="stretch")
