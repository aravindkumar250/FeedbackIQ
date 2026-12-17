"""Automated test suite for Stage 5: Groq LLM Agent & Deterministic Tool Calling."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx

from src.agent.orchestrator import FeedbackIQAgent
from src.agent.tools import TOOL_SCHEMAS, ToolRegistry


def _make_tool_call_response(tool_name: str, arguments: dict, call_id: str = "call_1"):
    tc = SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=tool_name, arguments=json.dumps(arguments)),
    )
    msg = SimpleNamespace(content=None, tool_calls=[tc])
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _make_text_response(text: str):
    msg = SimpleNamespace(content=text, tool_calls=None)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class TestStage5GroqAgent(unittest.TestCase):
    """Verify tool schemas, real tool execution, agent loop, caps, and error handling."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = ToolRegistry()

    def test_all_tool_schemas_match_registered_handlers(self) -> None:
        schema_names = {s["function"]["name"] for s in TOOL_SCHEMAS}
        handler_names = set(self.registry.tool_names)
        self.assertEqual(schema_names, handler_names)
        self.assertEqual(len(schema_names), 6)

    def test_all_six_tools_return_grounded_real_json(self) -> None:
        # 1. analyze_feedback
        res1 = json.loads(self.registry.execute("analyze_feedback", "{}"))
        self.assertEqual(res1["executive_summary"]["total_feedback"], 1200)

        # 2. get_top_issues
        res2 = json.loads(self.registry.execute("get_top_issues", '{"top_n": 3}'))
        self.assertEqual(res2["categories"][0]["issue_category"], "Delivery")
        self.assertEqual(res2["categories"][0]["negative_count"], 264)

        # 3. compare_periods
        res3 = json.loads(
            self.registry.execute(
                "compare_periods",
                {
                    "period_a_start": "2026-01-01",
                    "period_a_end": "2026-03-31",
                    "period_b_start": "2026-09-01",
                    "period_b_end": "2026-11-26",
                },
            )
        )
        self.assertEqual(res3["period_a"]["calendar_days"], 90)
        self.assertEqual(res3["period_b"]["calendar_days"], 87)

        # 4. get_sentiment_trends
        res4 = json.loads(self.registry.execute("get_sentiment_trends", '{"freq": "M"}'))
        self.assertIn("2026-11", res4["partial_periods"])

        # 5. get_product_history
        res5 = json.loads(
            self.registry.execute("get_product_history", '{"release_id": "REL001"}')
        )
        self.assertEqual(res5["comparisons"][0]["target_issue_category"], "Payment")
        self.assertTrue(
            any("causation" in n.lower() for n in res5["analytical_limitations"])
        )

        # 6. generate_priority_report
        res6 = json.loads(self.registry.execute("generate_priority_report", "{}"))
        self.assertEqual(res6["priorities"][0]["issue_category"], "Delivery")
        self.assertGreater(res6["priorities"][0]["priority_score"], 70.0)

    def test_invalid_tool_name_and_malformed_json_handled_gracefully(self) -> None:
        bad_tool = json.loads(self.registry.execute("non_existent_tool", "{}"))
        self.assertIn("error", bad_tool)

        bad_json = json.loads(self.registry.execute("get_top_issues", "{not valid json"))
        self.assertIn("error", bad_json)

        bad_arg = json.loads(
            self.registry.execute("get_top_issues", '{"unknown_param": 123}')
        )
        self.assertIn("error", bad_arg)

    def test_agent_executes_real_tool_and_returns_grounded_answer(self) -> None:
        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            _make_tool_call_response("get_top_issues", {"top_n": 3}, call_id="call_top"),
            _make_text_response(
                "Delivery is the #1 complaint with 264 negative records in this synthetic dataset."
            ),
        ]

        agent = FeedbackIQAgent(
            model="openai/gpt-oss-120b",
            tool_registry=self.registry,
            client=mock_client,
        )
        resp = agent.ask("What are customers complaining about most?")

        self.assertIsNone(resp.error)
        self.assertEqual(resp.steps_taken, 2)
        self.assertEqual(len(resp.tool_calls_executed), 1)
        self.assertEqual(resp.tool_calls_executed[0].tool_name, "get_top_issues")
        self.assertEqual(
            resp.tool_calls_executed[0].result["categories"][0]["negative_count"], 264
        )
        self.assertIn("264", resp.answer)

        # Verify the second Groq call received the real tool output as a role="tool" message
        second_call_messages = mock_client.chat.completions.create.call_args_list[1].kwargs["messages"]
        tool_messages = [m for m in second_call_messages if m.get("role") == "tool"]
        self.assertEqual(len(tool_messages), 1)
        self.assertIn('"negative_count": 264', tool_messages[0]["content"])

    def test_agent_rate_limit_triggers_fallback_model(self) -> None:
        fake_request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
        fake_response = httpx.Response(429, request=fake_request)
        rate_err = groq.RateLimitError("Rate limit exceeded", response=fake_response, body=None)

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = [
            rate_err,  # primary model fails (max_retries=0)
            _make_text_response("Answered via fallback model."),
        ]

        agent = FeedbackIQAgent(
            model="openai/gpt-oss-120b",
            fallback_model="openai/gpt-oss-20b",
            tool_registry=self.registry,
            client=mock_client,
            max_retries=0,
        )
        resp = agent.ask("Quick summary please")
        self.assertIsNone(resp.error)
        self.assertEqual(resp.model_used, "openai/gpt-oss-20b")
        self.assertEqual(resp.answer, "Answered via fallback model.")

    def test_agent_enforces_max_steps_cap(self) -> None:
        mock_client = MagicMock()
        # Model keeps calling tools past max_steps=2, then synthesizes when tools are disabled
        mock_client.chat.completions.create.side_effect = [
            _make_tool_call_response("get_top_issues", {"top_n": 2}, call_id="c1"),
            _make_tool_call_response("get_sentiment_trends", {"freq": "M"}, call_id="c2"),
            _make_text_response("Final grounded synthesis after reaching tool cap."),
        ]

        agent = FeedbackIQAgent(
            tool_registry=self.registry,
            client=mock_client,
            max_steps=2,
        )
        resp = agent.ask("Analyze everything.")
        self.assertIsNone(resp.error)
        self.assertEqual(resp.steps_taken, 2)
        self.assertEqual(len(resp.tool_calls_executed), 2)
        self.assertIn("synthesis", resp.answer.lower())

    def test_missing_api_key_raises_clear_error(self) -> None:
        with self.assertRaises(ValueError):
            FeedbackIQAgent(api_key="", tool_registry=self.registry)


if __name__ == "__main__":
    unittest.main()
