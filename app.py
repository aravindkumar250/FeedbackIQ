"""FeedbackIQ — Streamlit Application Entry Point.

Run locally from the FeedbackIQ root directory:
    streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config.settings import HINDSIGHT_ENABLED, PROCESSED_DATA_DIR
from src.dashboard.views import (
    render_agent_and_memory_tab,
    render_executive_overview,
    render_product_update_comparison,
    render_trends_and_emerging,
)

st.set_page_config(
    page_title="FeedbackIQ — AI Customer Feedback Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def load_processed_tables() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    enriched = PROCESSED_DATA_DIR / "enriched_customer_feedback.csv"
    cleaned = PROCESSED_DATA_DIR / "cleaned_customer_feedback.csv"
    fb_path = enriched if enriched.exists() else cleaned
    fb = pd.read_csv(fb_path, dtype={"product_version": str, "feedback_id": str})
    upd = pd.read_csv(
        PROCESSED_DATA_DIR / "cleaned_product_updates.csv",
        dtype={"product_version": str, "release_id": str},
    )
    act_path = PROCESSED_DATA_DIR / "cleaned_product_actions.csv"
    act = pd.read_csv(act_path, dtype={"action_id": str}) if act_path.exists() else pd.DataFrame()
    return fb, upd, act


def main() -> None:
    st.title("FeedbackIQ — Customer Feedback Intelligence Agent")
    st.caption(
        "Hack with Hyderabad 4.0 | AI Agents That Learn Using Hindsight | "
        "Synthetic Demonstration Dataset (not real customer evidence)"
    )

    try:
        feedback_df, updates_df, actions_df = load_processed_tables()
    except FileNotFoundError as exc:
        st.error(
            f"Processed dataset files not found: {exc}. "
            "Run Stage 2 (`python3 -m src.preprocessing.cleaner`) and Stage 3 (`python3 -m src.ml.pipeline`) first."
        )
        return

    # Sidebar Global Filters & Memory Toggle
    with st.sidebar:
        st.header("Dashboard Filters")
        min_d = pd.to_datetime(feedback_df["feedback_date"]).min().date()
        max_d = pd.to_datetime(feedback_df["feedback_date"]).max().date()

        date_range = st.date_input(
            "Date Range",
            value=(min_d, max_d),
            min_value=min_d,
            max_value=max_d,
            key="sidebar_date_range",
        )

        all_sources = sorted(feedback_df["source"].dropna().unique().tolist())
        selected_sources = st.multiselect(
            "Feedback Channels",
            options=all_sources,
            default=all_sources,
            key="sidebar_sources",
        )

        all_versions = sorted(feedback_df["product_version"].dropna().unique().tolist())
        selected_versions = st.multiselect(
            "Product Versions",
            options=all_versions,
            default=all_versions,
            key="sidebar_versions",
        )

        st.divider()
        st.header("AI & Hindsight Settings")
        use_hindsight = st.toggle(
            "Enable Hindsight Persistent Memory",
            value=HINDSIGHT_ENABLED,
            key="sidebar_hindsight_toggle",
        )
        if st.button("Clear Chat History", key="sidebar_clear_chat"):
            st.session_state["chat_messages"] = []
            st.rerun()

    # Apply Sidebar Filters
    filtered_df = feedback_df.copy()
    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_str, end_str = str(date_range[0]), str(date_range[1])
        filtered_df = filtered_df[
            (filtered_df["feedback_date"] >= start_str)
            & (filtered_df["feedback_date"] <= end_str)
        ]
    filtered_df = filtered_df[
        filtered_df["source"].isin(selected_sources)
        & filtered_df["product_version"].isin(selected_versions)
    ]

    # Main 4-Tab Interface
    tab1, tab2, tab3, tab4 = st.tabs([
        "Executive Overview",
        "Trends & Emerging Issues",
        "Product Update Impact",
        "AI Agent & Hindsight Memory",
    ])

    with tab1:
        render_executive_overview(filtered_df)
    with tab2:
        render_trends_and_emerging(filtered_df)
    with tab3:
        render_product_update_comparison(feedback_df, updates_df, actions_df)
    with tab4:
        render_agent_and_memory_tab(use_hindsight=use_hindsight)


if __name__ == "__main__":
    main()
