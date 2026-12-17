"""Tool schemas and deterministic Python bindings for the FeedbackIQ Groq agent.

Includes all 6 analytical tools from Stage 4 plus 2 Hindsight memory tools:
- `reflect_on_history`: reasons over accumulated Hindsight memories (`reflect()`).
- `record_product_decision`: retains explicit product-team decisions (`retain()`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd

from config.settings import PROCESSED_DATA_DIR
from src.analysis.metrics import (
    filter_feedback,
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


class FeedbackDataStore:
    """Loads and caches processed FeedbackIQ tables (easily swappable with SQLite)."""

    def __init__(self, processed_dir: Optional[Path | str] = None) -> None:
        self.processed_dir = (
            Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
        )
        self._feedback_df: Optional[pd.DataFrame] = None
        self._updates_df: Optional[pd.DataFrame] = None
        self._actions_df: Optional[pd.DataFrame] = None

    def load_feedback(self) -> pd.DataFrame:
        if self._feedback_df is None:
            enriched = self.processed_dir / "enriched_customer_feedback.csv"
            cleaned = self.processed_dir / "cleaned_customer_feedback.csv"
            path = enriched if enriched.exists() else cleaned
            if not path.exists():
                raise FileNotFoundError(
                    f"Processed feedback CSV not found in {self.processed_dir}. "
                    "Run Stage 2/3 first."
                )
            self._feedback_df = pd.read_csv(
                path, dtype={"product_version": str, "feedback_id": str}
            )
        return self._feedback_df

    def load_updates(self) -> pd.DataFrame:
        if self._updates_df is None:
            path = self.processed_dir / "cleaned_product_updates.csv"
            if not path.exists():
                raise FileNotFoundError(f"Product updates CSV not found: {path}")
            self._updates_df = pd.read_csv(
                path, dtype={"product_version": str, "release_id": str}
            )
        return self._updates_df

    def load_actions(self) -> pd.DataFrame:
        if self._actions_df is None:
            path = self.processed_dir / "cleaned_product_actions.csv"
            if not path.exists():
                self._actions_df = pd.DataFrame()
            else:
                self._actions_df = pd.read_csv(path, dtype={"action_id": str})
        return self._actions_df


CORE_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "analyze_feedback",
            "description": (
                "Compute an overall customer feedback summary (total volume, average rating, "
                "sentiment distribution, unresolved backlog, channel breakdown, and top categories) "
                "optionally filtered by date range, source channel, issue category, or product version."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "Optional inclusive start date (YYYY-MM-DD)."},
                    "end_date": {"type": "string", "description": "Optional inclusive end date (YYYY-MM-DD)."},
                    "source": {"type": "string", "description": "Optional feedback channel filter."},
                    "issue_category": {"type": "string", "description": "Optional issue category filter."},
                    "product_version": {"type": "string", "description": "Optional product version (e.g., '2.0', '2.1')."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_issues",
            "description": (
                "Return the most frequently reported customer complaints ranked by negative "
                "feedback volume, including top recurring complaint phrases and emerging issue flags."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "top_n": {"type": "integer", "description": "Number of top issue categories/phrases to return (default 5, max 8)."},
                    "start_date": {"type": "string", "description": "Optional inclusive start date (YYYY-MM-DD)."},
                    "end_date": {"type": "string", "description": "Optional inclusive end date (YYYY-MM-DD)."},
                    "source": {"type": "string", "description": "Optional feedback channel filter."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_periods",
            "description": (
                "Compare customer feedback volume, normalized daily rates, sentiment mix, "
                "average rating, and category-level shifts between two explicit date ranges."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "period_a_start": {"type": "string", "description": "Start date of Period A (YYYY-MM-DD)."},
                    "period_a_end": {"type": "string", "description": "End date of Period A (YYYY-MM-DD)."},
                    "period_b_start": {"type": "string", "description": "Start date of Period B (YYYY-MM-DD)."},
                    "period_b_end": {"type": "string", "description": "End date of Period B (YYYY-MM-DD)."},
                },
                "required": ["period_a_start", "period_a_end", "period_b_start", "period_b_end"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_sentiment_trends",
            "description": (
                "Compute monthly ('M') or weekly ('W') sentiment percentages, average ratings, "
                "daily feedback rates, and partial-period flags over time."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "freq": {"type": "string", "enum": ["M", "W"], "description": "'M' for monthly (default) or 'W' for weekly."},
                    "issue_category": {"type": "string", "description": "Optional issue category filter."},
                    "source": {"type": "string", "description": "Optional feedback channel filter."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_product_history",
            "description": (
                "Retrieve product updates, related product actions, and observational before/after "
                "comparisons for target issue categories around each release date, including "
                "explicit correlation-vs-causation limitations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "release_id": {"type": "string", "description": "Optional release ID (e.g., 'REL001', 'REL002', 'REL003')."},
                    "window_days": {"type": "integer", "description": "Calendar days before and after release date (default 60)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "generate_priority_report",
            "description": (
                "Generate the ranked 0-100 product issue priority report combining negative volume, "
                "severity, recent-vs-baseline trend velocity (emerging issues), and unresolved backlog."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "recent_days": {"type": "integer", "description": "Recent window in days anchored to latest feedback date (default 60)."},
                    "baseline_days": {"type": "integer", "description": "Preceding baseline window in days (default 120)."},
                },
                "required": [],
            },
        },
    },
]

MEMORY_TOOL_SCHEMAS: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "reflect_on_history",
            "description": (
                "Use Hindsight persistent memory (reflect) to synthesize lessons learned from "
                "previous feedback analyses, past product decisions, and recurring long-term patterns."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question to reflect on across accumulated historical memories.",
                    },
                    "focus_context": {
                        "type": "string",
                        "description": "Optional business context (e.g., 'Preparing for Q1 roadmap review').",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "record_product_decision",
            "description": (
                "Retain an important product-team decision, agreed action item, or strategic note "
                "into Hindsight persistent memory so future sessions remember it."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "decision_summary": {
                        "type": "string",
                        "description": "Concise summary of the product decision or lesson to remember.",
                    },
                    "issue_category": {
                        "type": "string",
                        "description": "Optional related issue category (e.g., 'Delivery', 'Payment').",
                    },
                },
                "required": ["decision_summary"],
            },
        },
    },
]

# Backward-compatible export of the 6 core analytical schemas
TOOL_SCHEMAS = CORE_TOOL_SCHEMAS


class ToolRegistry:
    """Binds Groq tool schemas to real deterministic Python analytical & Hindsight functions."""

    def __init__(
        self,
        data_store: Optional[FeedbackDataStore] = None,
        memory_manager: Optional[Any] = None,
    ) -> None:
        self.store = data_store if data_store is not None else FeedbackDataStore()
        self.memory_manager = memory_manager
        self._handlers: Dict[str, Callable[..., Dict[str, Any]]] = {
            "analyze_feedback": self.analyze_feedback,
            "get_top_issues": self.get_top_issues,
            "compare_periods": self.compare_periods,
            "get_sentiment_trends": self.get_sentiment_trends,
            "get_product_history": self.get_product_history,
            "generate_priority_report": self.generate_priority_report,
        }
        if self.memory_manager is not None:
            self._handlers["reflect_on_history"] = self.reflect_on_history
            self._handlers["record_product_decision"] = self.record_product_decision

    @property
    def schemas(self) -> List[Dict[str, Any]]:
        if self.memory_manager is not None:
            return CORE_TOOL_SCHEMAS + MEMORY_TOOL_SCHEMAS
        return CORE_TOOL_SCHEMAS

    @property
    def tool_names(self) -> List[str]:
        return list(self._handlers.keys())

    def analyze_feedback(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
        issue_category: Optional[str] = None,
        product_version: Optional[str] = None,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        filtered = filter_feedback(
            fb,
            start_date=start_date,
            end_date=end_date,
            source=source,
            issue_category=issue_category,
            product_version=product_version,
        )
        return {
            "filters_applied": {
                "start_date": start_date,
                "end_date": end_date,
                "source": source,
                "issue_category": issue_category,
                "product_version": product_version,
            },
            "executive_summary": get_executive_summary(filtered),
            "source_breakdown": get_source_analysis(filtered)["sources"],
            "top_categories": get_top_complaints(filtered, top_n=5)["categories"],
        }

    def get_top_issues(
        self,
        top_n: int = 5,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        safe_n = max(1, min(int(top_n), 8))
        complaints = get_top_complaints(
            fb, top_n=safe_n, start_date=start_date, end_date=end_date, source=source
        )
        emerging = detect_emerging_issues(fb, recent_days=60, baseline_days=120)
        return {
            **complaints,
            "emerging_issues": emerging["emerging_issues"],
            "emerging_windows": emerging["windows"],
        }

    def compare_periods(
        self,
        period_a_start: str,
        period_a_end: str,
        period_b_start: str,
        period_b_end: str,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        return compare_periods(
            fb,
            period_a_start=period_a_start,
            period_a_end=period_a_end,
            period_b_start=period_b_start,
            period_b_end=period_b_end,
        )

    def get_sentiment_trends(
        self,
        freq: str = "M",
        issue_category: Optional[str] = None,
        source: Optional[str] = None,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        return get_sentiment_trends(
            fb, freq=freq, issue_category=issue_category, source=source
        )

    def get_product_history(
        self,
        release_id: Optional[str] = None,
        window_days: int = 60,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        upd = self.store.load_updates()
        act = self.store.load_actions()
        safe_window = max(7, min(int(window_days), 180))
        return compare_before_after_update(
            fb, upd, act, release_id=release_id, window_days=safe_window
        )

    def generate_priority_report(
        self,
        recent_days: int = 60,
        baseline_days: int = 120,
    ) -> Dict[str, Any]:
        fb = self.store.load_feedback()
        safe_recent = max(14, min(int(recent_days), 180))
        safe_baseline = max(30, min(int(baseline_days), 365))
        priority = calculate_priority_scores(
            fb, recent_days=safe_recent, baseline_days=safe_baseline
        )
        emerging = detect_emerging_issues(
            fb, recent_days=safe_recent, baseline_days=safe_baseline
        )
        return {
            **priority,
            "emerging_issues": emerging["emerging_issues"],
        }

    def reflect_on_history(
        self,
        query: str,
        focus_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.memory_manager is None:
            return {"error": "Hindsight memory is not configured."}
        return self.memory_manager.reflect_on_memory(
            query=query,
            context=focus_context,
            budget="mid",
            include_facts=True,
        )

    def record_product_decision(
        self,
        decision_summary: str,
        issue_category: Optional[str] = None,
    ) -> Dict[str, Any]:
        if self.memory_manager is None:
            return {"error": "Hindsight memory is not configured."}
        tags = ["product_decision"]
        if issue_category:
            tags.append(issue_category.strip().lower())
        return self.memory_manager.retain_insight(
            content=f"Product team decision: {decision_summary.strip()}",
            context="product_team_decision",
            tags=tags,
            metadata={"issue_category": issue_category or "general"},
        )

    def execute(self, tool_name: str, raw_arguments: str | Dict[str, Any]) -> str:
        """Safely parse arguments, run the requested tool, and return a JSON string."""
        if tool_name not in self._handlers:
            return json.dumps(
                {
                    "error": f"Unknown tool '{tool_name}'.",
                    "available_tools": self.tool_names,
                }
            )

        if isinstance(raw_arguments, str):
            try:
                args = json.loads(raw_arguments) if raw_arguments.strip() else {}
            except json.JSONDecodeError as exc:
                return json.dumps(
                    {
                        "error": f"Invalid JSON arguments for tool '{tool_name}': {exc}",
                        "raw_arguments": raw_arguments,
                    }
                )
        elif isinstance(raw_arguments, dict):
            args = raw_arguments
        else:
            return json.dumps(
                {"error": f"Unsupported argument payload type for '{tool_name}'."}
            )

        if not isinstance(args, dict):
            return json.dumps(
                {"error": f"Tool '{tool_name}' expects a JSON object of named arguments."}
            )

        clean_args = {k: v for k, v in args.items() if v is not None}

        try:
            result = self._handlers[tool_name](**clean_args)
            return json.dumps(result, default=str)
        except TypeError as exc:
            return json.dumps(
                {"error": f"Invalid parameters for '{tool_name}': {exc}"}
            )
        except Exception as exc:  # noqa: BLE001
            return json.dumps(
                {"error": f"Tool '{tool_name}' execution failed: {exc}"}
            )
