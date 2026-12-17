"""Automated UI and interaction tests for Stage 7: FeedbackIQ Streamlit Application."""

from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from streamlit.testing.v1 import AppTest

from src.agent.orchestrator import AgentResponse, ToolExecutionRecord

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class TestStage7StreamlitApp(unittest.TestCase):
    """Test full Streamlit boot, KPI rendering, filters, tabs, chat, and Hindsight actions."""

    def test_app_boots_cleanly_and_renders_core_kpis(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        self.assertEqual(len(at.exception), 0, f"App raised exceptions: {at.exception}")
        self.assertEqual(len(at.tabs), 4)

        metric_map = {m.label: m.value for m in at.metric}
        self.assertEqual(metric_map.get("Total Feedback"), "1,200")
        self.assertEqual(metric_map.get("Average Rating"), "2.44 / 5")
        self.assertEqual(metric_map.get("Negative Sentiment"), "74.2%")
        self.assertEqual(metric_map.get("Unique Customers"), "248")

    def test_sidebar_filters_update_kpis_and_handle_empty_selection(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        # Filter down to a single channel: Social Media (268 rows)
        at.sidebar.multiselect(key="sidebar_sources").set_value(["Social Media"]).run()
        self.assertEqual(len(at.exception), 0)
        metric_map = {m.label: m.value for m in at.metric}
        self.assertEqual(metric_map.get("Total Feedback"), "268")

        # Empty selection must render warning cleanly instead of crashing
        at.sidebar.multiselect(key="sidebar_sources").set_value([]).run()
        self.assertEqual(len(at.exception), 0)
        self.assertTrue(len(at.warning) > 0)

    def test_trends_and_release_controls_interact_without_error(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=15)
        at.run()

        # Switch Trends to Weekly
        at.radio(key="trend_freq_radio").set_value("Weekly (W)").run()
        self.assertEqual(len(at.exception), 0)

        # Filter Product Update tab to REL001 with 30-day window
        at.selectbox(key="release_selector").set_value("REL001").run()
        at.slider(key="release_window_days").set_value(30).run()
        self.assertEqual(len(at.exception), 0)

    def test_chat_interaction_with_mocked_groq_and_hindsight_trace(self) -> None:
        fake_response = AgentResponse(
            answer="Delivery is the #1 issue with 264 negative complaints in the synthetic dataset.",
            tool_calls_executed=[
                ToolExecutionRecord(
                    tool_name="get_top_issues",
                    arguments={"top_n": 3},
                    result={"categories": [{"issue_category": "Delivery", "negative_count": 264}]},
                )
            ],
            recalled_memories=[
                {"type": "world", "text": "Delivery complaints increased +81.8% post-REL002."}
            ],
            retained_memory={"success": True, "bank_id": "feedbackiq-product-memory"},
            model_used="openai/gpt-oss-120b",
            steps_taken=2,
        )

        with patch("src.dashboard.views._execute_agent_turn", return_value=fake_response) as mock_turn:
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()

            at.chat_input[0].set_value("What are customers complaining about most?").run()
            self.assertEqual(len(at.exception), 0)
            mock_turn.assert_called_once()

            chat_msgs = at.session_state["chat_messages"]
            self.assertEqual(len(chat_msgs), 2)
            self.assertEqual(chat_msgs[0]["role"], "user")
            self.assertEqual(chat_msgs[1]["role"], "assistant")
            self.assertIn("264", chat_msgs[1]["content"])
            self.assertEqual(len(chat_msgs[1]["meta"]["recalled_memories"]), 1)

    def test_hindsight_seed_and_reflect_buttons(self) -> None:
        mock_mgr = MagicMock()
        mock_mgr.seed_historical_insights.return_value = {
            "bank_id": "feedbackiq-product-memory",
            "seeded_records_count": 15,
        }
        mock_mgr.reflect_on_memory.return_value = {
            "bank_id": "feedbackiq-product-memory",
            "reflection": "Delivery remains top priority; Payment improved in H2.",
            "supporting_facts": ["Fact 1"],
        }

        with patch("src.dashboard.views.HindsightMemoryManager", return_value=mock_mgr):
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()

            at.button(key="btn_seed_hindsight").click().run()
            self.assertEqual(len(at.exception), 0)
            mock_mgr.seed_historical_insights.assert_called_once()
            self.assertTrue(any("15" in s.value for s in at.success))

            at.button(key="btn_reflect_hindsight").click().run()
            self.assertEqual(len(at.exception), 0)
            mock_mgr.reflect_on_memory.assert_called_once()
            self.assertTrue(any("Delivery" in i.value for i in at.info))


if __name__ == "__main__":
    unittest.main()
