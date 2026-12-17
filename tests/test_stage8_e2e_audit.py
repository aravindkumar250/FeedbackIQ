"""End-to-end audit tests: SQLite persistence, API error handling, and Streamlit button flows."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import groq
import httpx
from streamlit.testing.v1 import AppTest

from config.settings import PROCESSED_DATA_DIR
from src.agent.orchestrator import AgentResponse, FeedbackIQAgent
from src.agent.tools import FeedbackDataStore, ToolRegistry
from src.analysis.metrics import get_top_complaints
from src.database.repository import FeedbackDatabase

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class TestStage8EndToEndAudit(unittest.TestCase):
    """Audit SQLite parity, Groq API error handling, and quick-demo UI buttons."""

    def test_sqlite_database_matches_processed_csv_analytics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db = FeedbackDatabase(db_path=Path(tmpdir) / "test_feedbackiq.db")
            counts = db.initialize_from_processed_csvs(PROCESSED_DATA_DIR)
            self.assertEqual(counts["customer_feedback"], 1200)
            self.assertEqual(counts["product_updates"], 3)
            self.assertEqual(counts["product_actions"], 3)

            fb = db.load_feedback()
            top = get_top_complaints(fb, top_n=3)
            self.assertEqual(top["categories"][0]["issue_category"], "Delivery")
            self.assertEqual(top["categories"][0]["negative_count"], 264)

            db.log_memory_event(
                bank_id="feedbackiq-product-memory",
                context="product_release_retrospective",
                document_id="feedbackiq-release-retro-REL002",
            )
            logs = db.get_memory_audit_log(limit=5)
            self.assertEqual(len(logs), 1)
            self.assertEqual(logs[0]["document_id"], "feedbackiq-release-retro-REL002")

    def test_groq_authentication_error_handled_gracefully(self) -> None:
        req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        resp = httpx.Response(401, request=req)
        auth_err = groq.AuthenticationError("Invalid API key", response=resp, body=None)

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = auth_err

        agent = FeedbackIQAgent(
            tool_registry=ToolRegistry(data_store=FeedbackDataStore()),
            client=mock_client,
        )
        out = agent.ask("Top issues?")
        self.assertIsNotNone(out.error)
        self.assertIn("authentication_error", out.error)
        self.assertIn("GROQ_API_KEY", out.answer)

    def test_streamlit_quick_demo_question_button_triggers_agent(self) -> None:
        fake_response = AgentResponse(
            answer="Delivery leads with 264 negative complaints.",
            model_used="openai/gpt-oss-120b",
            steps_taken=1,
        )
        with patch("src.dashboard.views._execute_agent_turn", return_value=fake_response) as mock_turn:
            at = AppTest.from_file(APP_PATH, default_timeout=15)
            at.run()
            at.button(key="sample_q_0").click().run()
            self.assertEqual(len(at.exception), 0)
            mock_turn.assert_called_once()
            self.assertEqual(len(at.session_state["chat_messages"]), 2)


if __name__ == "__main__":
    unittest.main()
