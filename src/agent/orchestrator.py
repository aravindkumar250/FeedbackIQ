"""Groq LLM tool-calling orchestrator integrated with Hindsight persistent memory.

Lifecycle for every user question when Hindsight is connected:
1. RECALL: Retrieve relevant historical insights & prior decisions from Hindsight.
2. REASON & ACT: Run bounded Groq tool-calling loop over deterministic analytics
   and Hindsight `reflect_on_history` / `record_product_decision` tools.
3. RETAIN: Selectively retain a distilled summary of new analytical insights so
   future sessions (even after app restarts) build on past findings.
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import groq
from groq import Groq

from config.settings import (
    AGENT_MAX_STEPS,
    AGENT_TEMPERATURE,
    GROQ_API_KEY,
    GROQ_FALLBACK_MODEL,
    GROQ_MODEL,
)
from src.agent.prompts import build_system_prompt
from src.agent.tools import ToolRegistry
from src.memory.hindsight_manager import HindsightMemoryManager

ANALYTICAL_TOOLS = {
    "analyze_feedback",
    "get_top_issues",
    "compare_periods",
    "get_sentiment_trends",
    "get_product_history",
    "generate_priority_report",
}


@dataclass
class ToolExecutionRecord:
    """Audit trace of a single tool call made by the agent."""

    tool_name: str
    arguments: Dict[str, Any]
    result: Dict[str, Any]


@dataclass
class AgentResponse:
    """Structured response returned by FeedbackIQAgent.ask()."""

    answer: str
    tool_calls_executed: List[ToolExecutionRecord] = field(default_factory=list)
    recalled_memories: List[Dict[str, Any]] = field(default_factory=list)
    retained_memory: Optional[Dict[str, Any]] = None
    model_used: str = ""
    steps_taken: int = 0
    error: Optional[str] = None
    memory_error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "model_used": self.model_used,
            "steps_taken": self.steps_taken,
            "error": self.error,
            "memory_error": self.memory_error,
            "recalled_memories": self.recalled_memories,
            "retained_memory": self.retained_memory,
            "tool_calls_executed": [
                {
                    "tool_name": rec.tool_name,
                    "arguments": rec.arguments,
                    "result": rec.result,
                }
                for rec in self.tool_calls_executed
            ],
        }


class FeedbackIQAgent:
    """LLM-powered customer feedback analysis agent backed by Groq + Hindsight."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        fallback_model: Optional[str] = None,
        tool_registry: Optional[ToolRegistry] = None,
        memory_manager: Optional[HindsightMemoryManager] = None,
        client: Optional[Any] = None,
        max_steps: int = AGENT_MAX_STEPS,
        temperature: float = AGENT_TEMPERATURE,
        max_retries: int = 2,
        auto_retain: bool = True,
    ) -> None:
        self.model = model or GROQ_MODEL
        self.fallback_model = fallback_model or GROQ_FALLBACK_MODEL
        self.max_steps = max(1, int(max_steps))
        self.temperature = float(temperature)
        self.max_retries = max(0, int(max_retries))
        self.memory_manager = memory_manager
        self.auto_retain = auto_retain

        if tool_registry is not None:
            self.registry = tool_registry
            if self.memory_manager is not None and self.registry.memory_manager is None:
                self.registry = ToolRegistry(
                    data_store=self.registry.store,
                    memory_manager=self.memory_manager,
                )
        else:
            self.registry = ToolRegistry(memory_manager=self.memory_manager)

        if client is not None:
            self.client = client
        else:
            resolved_key = api_key if api_key is not None else GROQ_API_KEY
            if not resolved_key or resolved_key.startswith("gsk_your_"):
                raise ValueError(
                    "Missing valid GROQ_API_KEY. Set GROQ_API_KEY in your .env file "
                    "or pass api_key explicitly."
                )
            self.client = Groq(api_key=resolved_key)

    def _call_groq_with_resilience(
        self,
        messages: List[Dict[str, Any]],
        use_tools: bool = True,
    ) -> tuple[Any, str]:
        """Call Groq Chat Completions with retry/backoff and model fallback."""
        models_to_try = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            models_to_try.append(self.fallback_model)

        last_exc: Optional[Exception] = None
        for active_model in models_to_try:
            for attempt in range(self.max_retries + 1):
                try:
                    kwargs: Dict[str, Any] = {
                        "model": active_model,
                        "messages": messages,
                        "temperature": self.temperature,
                    }
                    if use_tools:
                        kwargs["tools"] = self.registry.schemas
                        kwargs["tool_choice"] = "auto"

                    response = self.client.chat.completions.create(**kwargs)
                    return response, active_model
                except (
                    groq.RateLimitError,
                    groq.APITimeoutError,
                    groq.APIConnectionError,
                    groq.InternalServerError,
                ) as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep(0.5 * (2**attempt))
                        continue
                    break
                except (groq.NotFoundError, groq.BadRequestError) as exc:
                    last_exc = exc
                    break
                except groq.AuthenticationError:
                    raise

        raise RuntimeError(f"Groq API call failed across models {models_to_try}: {last_exc}")

    def _maybe_retain_interaction(
        self,
        user_question: str,
        answer: str,
        executed_records: List[ToolExecutionRecord],
    ) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Selectively retain a concise summary when analytical tools produced grounded findings."""
        if not self.auto_retain or self.memory_manager is None:
            return None, None

        analytical_used = [
            rec.tool_name
            for rec in executed_records
            if rec.tool_name in ANALYTICAL_TOOLS and "error" not in rec.result
        ]
        if not analytical_used:
            return None, None

        concise_answer = answer.strip().replace("\n", " ")
        if len(concise_answer) > 500:
            concise_answer = concise_answer[:497].rstrip() + "..."

        summary = (
            f"FeedbackIQ analysis insight | Question: '{user_question.strip()}' | "
            f"Tools used: {', '.join(sorted(set(analytical_used)))} | "
            f"Key finding: {concise_answer}"
        )
        try:
            retained = self.memory_manager.retain_insight(
                content=summary,
                context="agent_analysis_interaction",
                tags=["agent_interaction", "analysis_insight"],
                metadata={"tools": ",".join(sorted(set(analytical_used)))},
            )
            return retained, None
        except Exception as exc:  # noqa: BLE001
            return None, f"Hindsight retain failed: {exc}"

    def ask(
        self,
        user_question: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
        memory_context: Optional[str] = None,
    ) -> AgentResponse:
        """Recall Hindsight context, execute Groq tool-calling loop, and selectively retain."""
        if not user_question or not user_question.strip():
            return AgentResponse(
                answer="Please provide a non-empty question about customer feedback.",
                error="empty_question",
            )

        recalled_memories: List[Dict[str, Any]] = []
        memory_error: Optional[str] = None
        effective_memory_context = memory_context

        # Step 1: RECALL from Hindsight before reasoning
        if self.memory_manager is not None and not effective_memory_context:
            try:
                recalled_memories = self.memory_manager.recall_context(
                    query=user_question.strip(), top_k=5
                )
                effective_memory_context = HindsightMemoryManager.format_recalled_memories(
                    recalled_memories
                )
            except Exception as exc:  # noqa: BLE001
                memory_error = f"Hindsight recall unavailable: {exc}"

        messages: List[Dict[str, Any]] = [
            {
                "role": "system",
                "content": build_system_prompt(memory_context=effective_memory_context),
            }
        ]
        if chat_history:
            for turn in chat_history[-6:]:
                if turn.get("role") in ("user", "assistant") and turn.get("content"):
                    messages.append({"role": turn["role"], "content": turn["content"]})

        messages.append({"role": "user", "content": user_question.strip()})

        executed_records: List[ToolExecutionRecord] = []
        active_model = self.model

        try:
            for step in range(1, self.max_steps + 1):
                response, active_model = self._call_groq_with_resilience(
                    messages=messages, use_tools=True
                )
                assistant_msg = response.choices[0].message
                tool_calls = getattr(assistant_msg, "tool_calls", None) or []

                if not tool_calls:
                    content = (assistant_msg.content or "").strip() or "No response content returned by the model."
                    retained_meta, retain_err = self._maybe_retain_interaction(
                        user_question, content, executed_records
                    )
                    if retain_err:
                        memory_error = (
                            f"{memory_error}; {retain_err}" if memory_error else retain_err
                        )
                    return AgentResponse(
                        answer=content,
                        tool_calls_executed=executed_records,
                        recalled_memories=recalled_memories,
                        retained_memory=retained_meta,
                        model_used=active_model,
                        steps_taken=step,
                        memory_error=memory_error,
                    )

                messages.append(
                    {
                        "role": "assistant",
                        "content": assistant_msg.content or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.function.name,
                                    "arguments": tc.function.arguments,
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                )

                for tc in tool_calls:
                    t_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"
                    result_json = self.registry.execute(t_name, raw_args)

                    try:
                        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                    except json.JSONDecodeError:
                        parsed_args = {"_raw": raw_args}

                    try:
                        parsed_result = json.loads(result_json)
                    except json.JSONDecodeError:
                        parsed_result = {"_raw": result_json}

                    executed_records.append(
                        ToolExecutionRecord(
                            tool_name=t_name,
                            arguments=parsed_args if isinstance(parsed_args, dict) else {},
                            result=parsed_result if isinstance(parsed_result, dict) else {},
                        )
                    )

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "name": t_name,
                            "content": result_json,
                        }
                    )

            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Tool-call step limit reached. Synthesize the best grounded answer "
                        "using only the tool outputs already collected above."
                    ),
                }
            )
            final_resp, active_model = self._call_groq_with_resilience(
                messages=messages, use_tools=False
            )
            final_text = (final_resp.choices[0].message.content or "").strip()
            retained_meta, retain_err = self._maybe_retain_interaction(
                user_question, final_text, executed_records
            )
            if retain_err:
                memory_error = f"{memory_error}; {retain_err}" if memory_error else retain_err
            return AgentResponse(
                answer=final_text,
                tool_calls_executed=executed_records,
                recalled_memories=recalled_memories,
                retained_memory=retained_meta,
                model_used=active_model,
                steps_taken=self.max_steps,
                memory_error=memory_error,
            )

        except groq.AuthenticationError as exc:
            return AgentResponse(
                answer="Authentication failed with Groq API. Please check your GROQ_API_KEY in .env.",
                tool_calls_executed=executed_records,
                recalled_memories=recalled_memories,
                model_used=active_model,
                error=f"authentication_error: {exc}",
                memory_error=memory_error,
            )
        except Exception as exc:  # noqa: BLE001
            return AgentResponse(
                answer=(
                    "I encountered an error while querying the Groq API. "
                    "Please retry shortly or verify your network and model settings."
                ),
                tool_calls_executed=executed_records,
                recalled_memories=recalled_memories,
                model_used=active_model,
                error=str(exc),
                memory_error=memory_error,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="FeedbackIQ Groq + Hindsight Agent CLI")
    parser.add_argument("--query", type=str, required=True, help="Question to ask FeedbackIQ.")
    parser.add_argument(
        "--with-memory",
        action="store_true",
        help="Enable live Hindsight persistent memory (recall + reflect + retain).",
    )
    args = parser.parse_args()

    mem_manager = HindsightMemoryManager() if args.with_memory else None
    try:
        agent = FeedbackIQAgent(memory_manager=mem_manager)
        resp = agent.ask(args.query)
        print(
            f"\n[Model: {resp.model_used} | Steps: {resp.steps_taken} | "
            f"Tools: {[t.tool_name for t in resp.tool_calls_executed]} | "
            f"Recalled: {len(resp.recalled_memories)} | "
            f"Retained: {bool(resp.retained_memory)}]"
        )
        if resp.memory_error:
            print(f"[Memory Warning: {resp.memory_error}]")
        if resp.error:
            print(f"[Error: {resp.error}]")
        print("\n" + resp.answer)
    finally:
        if mem_manager is not None:
            mem_manager.close()


if __name__ == "__main__":
    main()
