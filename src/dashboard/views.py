"""Modular Streamlit dashboard views and helper components for FeedbackIQ."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config.settings import (
    GROQ_API_KEY,
    GROQ_MODEL,
    HINDSIGHT_API_URL,
    HINDSIGHT_BANK_ID,
)
from src.agent.orchestrator import AgentResponse, FeedbackIQAgent
from src.analysis.metrics import (
    get_executive_summary,
    get_source_analysis,
    get_top_complaints,
)
from src.analysis.priority import calculate_priority_scores
from src.analysis.trends import (
    compare_before_after_update,
    compare_periods,
    detect_emerging_issues,
    get_sentiment_trends,
)
from src.analysis.visualizations import (
    plot_emerging_issues,
    plot_priority_scores,
    plot_release_before_after,
    plot_sentiment_trends,
    plot_source_breakdown,
    plot_top_complaints,
)
from src.memory.hindsight_manager import HindsightMemoryManager

SAMPLE_DEMO_QUESTIONS = [
    "What are customers complaining about most?",
    "Which problems are increasing right now?",
    "Are customers becoming more satisfied over time?",
    "Did release REL002 improve Delivery complaints?",
    "Which issues should the product team prioritize?",
    "Compare Q1 (Jan-Mar) vs late H2 (Sep-Nov) feedback.",
    "What did you learn from previous feedback analyses?",
]


def plot_sentiment_donut(summary: Dict[str, Any]) -> go.Figure:
    """Compact donut chart for sentiment distribution."""
    dist = summary.get("sentiment_distribution", {})
    labels = ["Negative", "Neutral", "Positive"]
    values = [dist.get(lbl, {}).get("count", 0) for lbl in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.52,
                marker_colors=["#d9534f", "#f0ad4e", "#5cb85c"],
                textinfo="label+percent",
            )
        ]
    )
    fig.update_layout(
        title="Sentiment Distribution",
        margin=dict(t=45, b=10, l=10, r=10),
        height=380,
        showlegend=False,
    )
    return fig


def render_executive_overview(filtered_df: pd.DataFrame) -> None:
    """Tab 1: Executive summary, KPIs, sentiment, top complaints, priority, and channels."""
    if filtered_df.empty:
        st.warning("No feedback records match the current sidebar filters. Broaden your selection.")
        return

    summary = get_executive_summary(filtered_df)
    top_complaints = get_top_complaints(filtered_df, top_n=8)
    source_analysis = get_source_analysis(filtered_df)
    priority_scores = calculate_priority_scores(filtered_df, recent_days=60, baseline_days=120)

    # KPI Row
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Total Feedback", f"{summary['total_feedback']:,}")
    avg_r = summary.get("average_rating")
    col2.metric("Average Rating", f"{avg_r:.2f} / 5" if avg_r is not None else "N/A")
    col3.metric(
        "Negative Sentiment",
        f"{summary['sentiment_distribution']['Negative']['pct']:.1f}%",
        delta=f"{summary['sentiment_distribution']['Negative']['count']} items",
        delta_color="inverse",
    )
    col4.metric(
        "Unresolved Backlog",
        f"{summary['unresolved_backlog']['pct']:.1f}%",
        delta=f"{summary['unresolved_backlog']['count']} open/in-progress",
        delta_color="off",
    )
    col5.metric(
        "Unique Customers",
        f"{summary['unique_customers']:,}",
    )

    st.caption(
        f"Filtered window: **{summary['date_range']['start']}** to **{summary['date_range']['end']}** "
        f"({summary['date_range']['active_days']} active days) | "
        f"Flagged rating-vs-sentiment mismatches: **{summary['rating_sentiment_mismatches']}**"
    )

    # Row 1: Sentiment Distribution + Top Complaints
    left, right = st.columns([1, 1.6])
    with left:
        st.plotly_chart(plot_sentiment_donut(summary), width="stretch")
    with right:
        st.plotly_chart(plot_top_complaints(top_complaints), width="stretch")

    # Row 2: Priority Ranking + Source Distribution
    left2, right2 = st.columns(2)
    with left2:
        st.plotly_chart(plot_priority_scores(priority_scores), width="stretch")
    with right2:
        st.plotly_chart(plot_source_breakdown(source_analysis), width="stretch")

    # Detailed Tables
    with st.expander("Issue Category Priority Breakdown (0–100 Composite Score)", expanded=True):
        prio_df = pd.DataFrame(priority_scores["priorities"])
        if not prio_df.empty:
            display_cols = [
                "rank",
                "issue_category",
                "priority_score",
                "priority_tier",
                "negative_count",
                "avg_rating",
                "recent_velocity_pct_change",
                "trend_status",
                "unresolved_negative_pct",
            ]
            st.dataframe(prio_df[display_cols], width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Top Recurring Complaint Phrases")
        phrases_df = pd.DataFrame(top_complaints["top_phrases"])
        if not phrases_df.empty:
            st.dataframe(phrases_df, width="stretch", hide_index=True)
    with col_b:
        st.subheader("Feedback Channel Breakdown")
        src_df = pd.DataFrame(source_analysis["sources"])
        if not src_df.empty:
            st.dataframe(
                src_df[
                    [
                        "source",
                        "feedback_count",
                        "volume_share_pct",
                        "avg_rating",
                        "negative_pct",
                        "top_negative_category",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )


def render_trends_and_emerging(filtered_df: pd.DataFrame) -> None:
    """Tab 2: Monthly/Weekly sentiment trends, emerging issues, and custom period comparison."""
    if filtered_df.empty:
        st.warning("No feedback records match the current sidebar filters.")
        return

    freq_choice = st.radio(
        "Trend Aggregation Granularity",
        options=["Monthly (M)", "Weekly (W)"],
        horizontal=True,
        key="trend_freq_radio",
    )
    freq_code = "M" if "Monthly" in freq_choice else "W"
    trends = get_sentiment_trends(filtered_df, freq=freq_code)

    st.plotly_chart(plot_sentiment_trends(trends), width="stretch")
    if trends.get("partial_periods"):
        st.info(trends["caveat"])

    st.subheader("Emerging vs. Declining Issues")
    c1, c2 = st.columns(2)
    recent_days = c1.slider("Recent window (days)", 30, 120, 60, step=15, key="emerging_recent_days")
    baseline_days = c2.slider("Baseline window (days)", 60, 180, 120, step=30, key="emerging_baseline_days")

    emerging = detect_emerging_issues(
        filtered_df, recent_days=recent_days, baseline_days=baseline_days
    )
    st.plotly_chart(plot_emerging_issues(emerging), width="stretch")

    em_df = pd.DataFrame(emerging["all_categories"])
    if not em_df.empty:
        st.dataframe(
            em_df[
                [
                    "issue_category",
                    "trend_status",
                    "baseline_negative_count",
                    "recent_negative_count",
                    "baseline_neg_daily_rate",
                    "recent_neg_daily_rate",
                    "daily_rate_pct_change",
                    "share_delta_pp",
                ]
            ],
            width="stretch",
            hide_index=True,
        )

    st.subheader("Custom Period-over-Period Comparison")
    min_date = pd.to_datetime(filtered_df["feedback_date"]).min().date()
    max_date = pd.to_datetime(filtered_df["feedback_date"]).max().date()
    mid_date = min_date + (max_date - min_date) // 2

    pcol1, pcol2 = st.columns(2)
    with pcol1:
        period_a = st.date_input(
            "Period A (Baseline)",
            value=(min_date, mid_date),
            min_value=min_date,
            max_value=max_date,
            key="period_a_range",
        )
    with pcol2:
        period_b = st.date_input(
            "Period B (Comparison)",
            value=(mid_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="period_b_range",
        )

    if isinstance(period_a, tuple) and len(period_a) == 2 and isinstance(period_b, tuple) and len(period_b) == 2:
        comp = compare_periods(
            filtered_df,
            period_a_start=str(period_a[0]),
            period_a_end=str(period_a[1]),
            period_b_start=str(period_b[0]),
            period_b_end=str(period_b[1]),
        )
        m1, m2, m3 = st.columns(3)
        m1.metric(
            "Daily Feedback Rate Change",
            f"{comp['period_b']['daily_feedback_rate']:.2f}/day",
            delta=f"{comp['deltas']['daily_feedback_rate_pct_change']}% vs Period A",
        )
        m2.metric(
            "Negative Rate (Period B)",
            f"{comp['period_b']['negative_pct']:.1f}%",
            delta=f"{comp['deltas']['negative_pct_point_change']:+.1f} pp",
            delta_color="inverse",
        )
        r_b = comp["period_b"]["avg_rating"]
        r_delta = comp["deltas"]["avg_rating_delta"]
        m3.metric(
            "Avg Rating (Period B)",
            f"{r_b:.2f}" if r_b is not None else "N/A",
            delta=f"{r_delta:+.2f}" if r_delta is not None else None,
        )
        shifts_df = pd.DataFrame(comp["category_shifts"])
        if not shifts_df.empty:
            st.dataframe(shifts_df, width="stretch", hide_index=True)


def render_product_update_comparison(
    feedback_df: pd.DataFrame,
    updates_df: pd.DataFrame,
    actions_df: pd.DataFrame,
) -> None:
    """Tab 3: Observational before/after product update analysis with causal caveats."""
    if feedback_df.empty or updates_df.empty:
        st.warning("Feedback or product updates data is unavailable.")
        return

    col1, col2 = st.columns([1, 2])
    release_options = ["All Releases"] + updates_df["release_id"].tolist()
    selected_release = col1.selectbox("Filter Release", release_options, key="release_selector")
    window_days = col2.slider(
        "Pre/Post Comparison Window (days before & after release)",
        min_value=30,
        max_value=90,
        value=60,
        step=15,
        key="release_window_days",
    )

    rel_id = None if selected_release == "All Releases" else selected_release
    rel_result = compare_before_after_update(
        feedback_df, updates_df, actions_df, release_id=rel_id, window_days=window_days
    )

    st.plotly_chart(plot_release_before_after(rel_result), width="stretch")

    st.warning(
        "**Analytical Limitation (Correlation, Not Causation):** "
        + " ".join(rel_result["analytical_limitations"][:2])
    )

    for comp in rel_result["comparisons"]:
        with st.container(border=True):
            st.markdown(
                f"### {comp['release_id']} — Version `{comp['product_version']}` "
                f"({comp['release_date']}) | Target: **{comp['target_issue_category']}**"
            )
            st.write(f"**Release Change:** {comp['change_description']}")
            act = comp.get("related_action")
            if act:
                st.caption(
                    f"Linked Product Action `{act['action_id']}` ({act['action_date']}, "
                    f"status: {act['status']}): {act['action_description']}"
                )
            k1, k2, k3 = st.columns(3)
            k1.metric(
                "Target Neg Rate (Before)",
                f"{comp['target_category_before']['negative_daily_rate']:.3f} / day",
                delta=f"{comp['target_category_before']['negative_count']} neg items",
                delta_color="off",
            )
            pct_chg = comp["target_deltas"]["negative_daily_rate_pct_change"]
            k2.metric(
                "Target Neg Rate (After)",
                f"{comp['target_category_after']['negative_daily_rate']:.3f} / day",
                delta=f"{pct_chg:+.1f}%" if pct_chg is not None else "N/A",
                delta_color="inverse",
            )
            r_delta = comp["target_deltas"]["avg_rating_delta"]
            k3.metric(
                "Target Avg Rating (After)",
                f"{comp['target_category_after']['avg_rating']:.2f}"
                if comp["target_category_after"]["avg_rating"] is not None
                else "N/A",
                delta=f"{r_delta:+.2f} vs before" if r_delta is not None else None,
            )
            st.caption(f"Observed pattern: *{comp['observed_direction']}*")


def render_agent_and_memory_tab(
    use_hindsight: bool,
    agent_factory: Optional[Callable[[bool], FeedbackIQAgent]] = None,
    memory_factory: Optional[Callable[[], HindsightMemoryManager]] = None,
) -> None:
    """Tab 4: Conversational Groq AI agent with live tool & Hindsight memory traces."""
    if "chat_messages" not in st.session_state:
        st.session_state["chat_messages"] = []
    if "pending_prompt" not in st.session_state:
        st.session_state["pending_prompt"] = None

    # Hindsight Memory Controls Panel
    with st.expander("Hindsight Persistent Memory Console (Seed, Reflect & Record Decision)", expanded=False):
        st.caption(
            f"Endpoint: `{HINDSIGHT_API_URL}` | Bank ID: `{HINDSIGHT_BANK_ID}` | "
            f"Active for chat: **{'Enabled' if use_hindsight else 'Disabled'}**"
        )
        mcol1, mcol2 = st.columns(2)
        if mcol1.button("Seed 15 Historical Insights into Hindsight", key="btn_seed_hindsight"):
            try:
                mgr = memory_factory() if memory_factory else HindsightMemoryManager()
                res = mgr.seed_historical_insights()
                mgr.close()
                st.success(
                    f"Seeded {res['seeded_records_count']} distilled summaries into bank `{res['bank_id']}`."
                )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not seed Hindsight memory: {exc}")

        if mcol2.button("Run Hindsight Reflect (What Did Agent Learn?)", key="btn_reflect_hindsight"):
            try:
                mgr = memory_factory() if memory_factory else HindsightMemoryManager()
                ref = mgr.reflect_on_memory(
                    query="What key lessons, recurring problems, and release patterns has FeedbackIQ learned across past analyses?",
                    context="Hackathon live dashboard reflection",
                    include_facts=True,
                )
                mgr.close()
                st.info(ref["reflection"])
            except Exception as exc:  # noqa: BLE001
                st.error(f"Could not reflect on Hindsight memory: {exc}")

        with st.form("record_decision_form", clear_on_submit=True):
            dec_text = st.text_input(
                "Record a Product Team Decision into Hindsight (persists across restarts):",
                placeholder="e.g., Prioritize Delivery tracking alerts for v2.4 after REL002 analysis",
            )
            dec_cat = st.selectbox(
                "Related Category",
                [
                    "Delivery",
                    "App Performance",
                    "Payment",
                    "Pricing & Offers",
                    "Search & Discovery",
                    "Returns & Refunds",
                    "Customer Support",
                    "Product Quality",
                    "General",
                ],
            )
            submitted = st.form_submit_button("Retain Decision in Hindsight")
            if submitted and dec_text.strip():
                try:
                    mgr = memory_factory() if memory_factory else HindsightMemoryManager()
                    res = mgr.retain_insight(
                        content=f"Product team decision ({dec_cat}): {dec_text.strip()}",
                        context="product_team_decision",
                        tags=["product_decision", dec_cat.lower()],
                        metadata={"issue_category": dec_cat},
                    )
                    mgr.close()
                    st.success(f"Retained decision in bank `{res['bank_id']}` (items: {res['items_count']}).")
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to retain decision: {exc}")

    # Quick-Click Hackathon Demo Prompts
    st.markdown("**Quick Demo Questions:**")
    btn_cols = st.columns(4)
    for idx, q in enumerate(SAMPLE_DEMO_QUESTIONS):
        if btn_cols[idx % 4].button(q, key=f"sample_q_{idx}"):
            st.session_state["pending_prompt"] = q

    # Render chat history
    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant":
                meta = msg.get("meta", {})
                if meta.get("memory_error"):
                    st.warning(f"Memory note: {meta['memory_error']}")
                if meta.get("tool_calls"):
                    with st.expander(f"Tools Executed ({len(meta['tool_calls'])})"):
                        for tc in meta["tool_calls"]:
                            st.markdown(f"**`{tc['tool_name']}`** — args: `{json.dumps(tc['arguments'])}`")
                            st.json(tc["result"])
                if meta.get("recalled_memories") or meta.get("retained_memory"):
                    with st.expander("Hindsight Memory Trace (Recalled & Retained)"):
                        recalled = meta.get("recalled_memories") or []
                        st.markdown(f"**Recalled before answering ({len(recalled)}):**")
                        if recalled:
                            for r in recalled:
                                st.markdown(f"- `[{r.get('type', 'memory')}]` {r.get('text', '')}")
                        else:
                            st.caption("No prior memories matched this query.")
                        if meta.get("retained_memory"):
                            st.markdown(
                                f"**Retained after turn:** Yes (`bank_id={meta['retained_memory'].get('bank_id')}`)"
                            )

    typed_prompt = st.chat_input("Ask FeedbackIQ about complaints, trends, releases, or past insights...")
    active_prompt = typed_prompt or st.session_state.pop("pending_prompt", None)

    if active_prompt:
        st.session_state["chat_messages"].append({"role": "user", "content": active_prompt})
        with st.chat_message("user"):
            st.markdown(active_prompt)

        with st.chat_message("assistant"):
            with st.spinner(f"Analyzing with Groq ({GROQ_MODEL}) & Hindsight memory..."):
                resp = _execute_agent_turn(
                    prompt=active_prompt,
                    history=st.session_state["chat_messages"][:-1],
                    use_hindsight=use_hindsight,
                    agent_factory=agent_factory,
                )
            st.markdown(resp.answer)
            if resp.memory_error:
                st.warning(f"Memory note: {resp.memory_error}")

            tool_dicts = [
                {"tool_name": t.tool_name, "arguments": t.arguments, "result": t.result}
                for t in resp.tool_calls_executed
            ]
            if tool_dicts:
                with st.expander(f"Tools Executed ({len(tool_dicts)})"):
                    for tc in tool_dicts:
                        st.markdown(f"**`{tc['tool_name']}`** — args: `{json.dumps(tc['arguments'])}`")
                        st.json(tc["result"])
            if resp.recalled_memories or resp.retained_memory:
                with st.expander("Hindsight Memory Trace (Recalled & Retained)"):
                    st.markdown(f"**Recalled before answering ({len(resp.recalled_memories)}):**")
                    for r in resp.recalled_memories:
                        st.markdown(f"- `[{r.get('type', 'memory')}]` {r.get('text', '')}")
                    if resp.retained_memory:
                        st.markdown(
                            f"**Retained after turn:** Yes (`bank_id={resp.retained_memory.get('bank_id')}`)"
                        )

        st.session_state["chat_messages"].append(
            {
                "role": "assistant",
                "content": resp.answer,
                "meta": {
                    "model_used": resp.model_used,
                    "tool_calls": tool_dicts,
                    "recalled_memories": resp.recalled_memories,
                    "retained_memory": resp.retained_memory,
                    "memory_error": resp.memory_error,
                },
            }
        )


def _execute_agent_turn(
    prompt: str,
    history: List[Dict[str, Any]],
    use_hindsight: bool,
    agent_factory: Optional[Callable[[bool], FeedbackIQAgent]] = None,
) -> AgentResponse:
    """Safely instantiate (or inject) FeedbackIQAgent and run one question."""
    if agent_factory is not None:
        agent = agent_factory(use_hindsight)
        return agent.ask(
            prompt,
            chat_history=[{"role": m["role"], "content": m["content"]} for m in history],
        )

    if not GROQ_API_KEY or GROQ_API_KEY.startswith("gsk_your_"):
        return AgentResponse(
            answer=(
                "**GROQ_API_KEY is not configured yet.** Copy `.env.example` to `.env`, "
                "add your Groq API key, and restart Streamlit to chat with the live AI agent."
            ),
            error="missing_groq_api_key",
        )

    mem_manager = HindsightMemoryManager() if use_hindsight else None
    try:
        agent = FeedbackIQAgent(memory_manager=mem_manager)
        return agent.ask(
            prompt,
            chat_history=[{"role": m["role"], "content": m["content"]} for m in history],
        )
    except Exception as exc:  # noqa: BLE001
        return AgentResponse(
            answer=f"Unable to complete agent request: {exc}",
            error=str(exc),
        )
    finally:
        if mem_manager is not None:
            mem_manager.close()
