"""Automated test suite for Stage 6: Official Hindsight Persistent Memory Integration."""

from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from src.agent.orchestrator import FeedbackIQAgent
from src.agent.tools import ToolRegistry
from src.memory.hindsight_manager import HindsightMemoryManager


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


class TestStage6HindsightMemory(unittest.TestCase):
    """Verify Hindsight retain/recall/reflect SDK bindings, seeding, and agent lifecycle."""

    def _build_mock_hindsight_sdk(self) -> MagicMock:
        mock_sdk = MagicMock()
        mock_sdk.create_bank.return_value = SimpleNamespace(
            bank_id="feedbackiq-test-bank"
        )
        mock_sdk.retain.return_value = SimpleNamespace(
            success=True, bank_id="feedbackiq-test-bank", items_count=1
        )
        mock_sdk.recall.return_value = SimpleNamespace(
            results=[
                SimpleNamespace(
                    id="mem_1",
                    type="world",
                    text="Delivery complaints rose +81.8% in the 60-day window after REL002 (correlational).",
                    context="product_release_retrospective",
                    occurred_start="2026-07-09",
                    document_id="feedbackiq-release-retro-REL002",
                    tags=["product_release", "delivery"],
                )
            ]
        )
        mock_sdk.reflect.return_value = SimpleNamespace(
            text="Across prior analyses, Delivery remains the top unresolved issue even after REL002, whereas Payment complaints declined in H2.",
            based_on=[
                SimpleNamespace(text="REL002 targeted Delivery on 2026-07-09."),
                SimpleNamespace(text="Delivery holds P0 Critical priority (74.80)."),
            ],
        )
        return mock_sdk

    def test_seeding_distills_summaries_not_raw_rows(self) -> None:
        mock_sdk = self._build_mock_hindsight_sdk()
        manager = HindsightMemoryManager(
            base_url="http://localhost:8888",
            bank_id="feedbackiq-test-bank",
            client=mock_sdk,
        )

        result = manager.seed_historical_insights()
        # 11 monthly digests + 3 release retrospectives + 1 priority snapshot = 15 (NOT 1,200 raw rows)
        self.assertEqual(result["seeded_records_count"], 15)
        mock_sdk.create_bank.assert_called_once()
        self.assertEqual(mock_sdk.retain.call_count, 15)

        # Verify every retained call includes deterministic document_id and non-empty content
        doc_ids = [
            call.kwargs["document_id"] for call in mock_sdk.retain.call_args_list
        ]
        self.assertEqual(len(set(doc_ids)), 15)
        self.assertIn("feedbackiq-release-retro-REL002", doc_ids)
        self.assertIn("feedbackiq-monthly-digest-2026-11", doc_ids)

    def test_recall_and_reflect_sdk_bindings(self) -> None:
        mock_sdk = self._build_mock_hindsight_sdk()
        manager = HindsightMemoryManager(
            base_url="http://localhost:8888",
            bank_id="feedbackiq-test-bank",
            client=mock_sdk,
        )

        recalled = manager.recall_context("What happened after REL002?")
        self.assertEqual(len(recalled), 1)
        self.assertIn("REL002", recalled[0]["text"])
        mock_sdk.recall.assert_called_once()

        reflected = manager.reflect_on_memory(
            "What did the agent learn from previous analyses?"
        )
        self.assertIn("Delivery", reflected["reflection"])
        self.assertEqual(len(reflected["supporting_facts"]), 2)
        mock_sdk.reflect.assert_called_once()

    def test_agent_recalls_before_reasoning_and_retains_after_analytics(self) -> None:
        mock_sdk = self._build_mock_hindsight_sdk()
        manager = HindsightMemoryManager(
            base_url="http://localhost:8888",
            bank_id="feedbackiq-test-bank",
            client=mock_sdk,
        )
        registry = ToolRegistry(memory_manager=manager)
        self.assertIn("reflect_on_history", registry.tool_names)
        self.assertIn("record_product_decision", registry.tool_names)
        self.assertEqual(len(registry.schemas), 8)

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.side_effect = [
            _make_tool_call_response("get_top_issues", {"top_n": 3}, call_id="c1"),
            _make_text_response(
                "Delivery remains #1 with 264 negative complaints, consistent with our recalled REL002 retrospective."
            ),
        ]

        agent = FeedbackIQAgent(
            tool_registry=registry,
            memory_manager=manager,
            client=mock_groq,
            auto_retain=True,
        )
        resp = agent.ask("Are Delivery complaints still our biggest issue?")

        self.assertIsNone(resp.error)
        self.assertIsNone(resp.memory_error)
        self.assertEqual(len(resp.recalled_memories), 1)
        self.assertIsNotNone(resp.retained_memory)
        self.assertTrue(resp.retained_memory["success"])

        # Verify recalled memory was injected into Groq's system prompt
        first_call_msgs = mock_groq.chat.completions.create.call_args_list[0].kwargs["messages"]
        self.assertEqual(first_call_msgs[0]["role"], "system")
        self.assertIn("RECALLED HISTORICAL MEMORY", first_call_msgs[0]["content"])
        self.assertIn("REL002", first_call_msgs[0]["content"])

        # Verify post-turn insight was retained via Hindsight SDK
        mock_sdk.retain.assert_called_once()
        retain_kwargs = mock_sdk.retain.call_args.kwargs
        self.assertEqual(retain_kwargs["context"], "agent_analysis_interaction")
        self.assertIn("get_top_issues", retain_kwargs["content"])

    def test_agent_handles_reflect_tool_and_graceful_memory_outage(self) -> None:
        # 1. Verify reflect_on_history tool execution through ToolRegistry
        mock_sdk = self._build_mock_hindsight_sdk()
        manager = HindsightMemoryManager(
            base_url="http://localhost:8888",
            bank_id="feedbackiq-test-bank",
            client=mock_sdk,
        )
        registry = ToolRegistry(memory_manager=manager)
        reflect_out = json.loads(
            registry.execute(
                "reflect_on_history",
                {"query": "What have we learned from prior feedback?"},
            )
        )
        self.assertIn("Delivery", reflect_out["reflection"])

        # 2. Verify graceful degradation if Hindsight server is unreachable
        broken_sdk = MagicMock()
        broken_sdk.recall.side_effect = ConnectionError("Hindsight server offline")
        broken_sdk.retain.side_effect = ConnectionError("Hindsight server offline")
        broken_manager = HindsightMemoryManager(
            base_url="http://localhost:8888",
            bank_id="feedbackiq-test-bank",
            client=broken_sdk,
        )

        mock_groq = MagicMock()
        mock_groq.chat.completions.create.return_value = _make_text_response(
            "Answered cleanly even while memory server is offline."
        )
        agent = FeedbackIQAgent(
            memory_manager=broken_manager,
            client=mock_groq,
        )
        resp = agent.ask("Give me a quick status check.")
        self.assertIsNone(resp.error)
        self.assertIsNotNone(resp.memory_error)
        self.assertIn("Hindsight recall unavailable", resp.memory_error)
        self.assertEqual(resp.answer, "Answered cleanly even while memory server is offline.")


if __name__ == "__main__":
    unittest.main()
