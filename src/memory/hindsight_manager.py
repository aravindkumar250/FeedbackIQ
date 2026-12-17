"""Official Hindsight persistent memory integration for FeedbackIQ.

Uses the verified `hindsight-client` Python SDK (`from hindsight_client import Hindsight`)
to persist distilled analytical summaries, release retrospectives, priority snapshots,
and product-team decisions across sessions and application restarts.

Never stores raw individual feedback rows in Hindsight; raw rows stay in CSV/SQLite.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from hindsight_client import Hindsight

from config.settings import (
    HINDSIGHT_API_KEY,
    HINDSIGHT_API_URL,
    HINDSIGHT_BANK_ID,
    PROCESSED_DATA_DIR,
)
from src.analysis.metrics import get_top_complaints
from src.analysis.priority import calculate_priority_scores
from src.analysis.trends import (
    compare_before_after_update,
    detect_emerging_issues,
    get_sentiment_trends,
)

FEEDBACKIQ_RETAIN_MISSION = (
    "Extract and remember recurring e-commerce customer pain points, monthly sentiment "
    "and rating trends, product release outcomes (strictly noting correlation vs. causation), "
    "emerging issue alerts, and product-team prioritization decisions."
)

FEEDBACKIQ_REFLECT_MISSION = (
    "Synthesize historical customer feedback patterns, track whether previously reported "
    "issues persisted or improved after product updates, and offer grounded, decision-oriented "
    "recommendations for the product team while stating analytical limitations honestly."
)


class HindsightMemoryManager:
    """Thin, resilient wrapper around the official Hindsight Python SDK."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        bank_id: Optional[str] = None,
        client: Optional[Any] = None,
        timeout: float = 60.0,
    ) -> None:
        self.base_url = (base_url or HINDSIGHT_API_URL).rstrip("/")
        resolved_key = api_key if api_key is not None else HINDSIGHT_API_KEY
        if resolved_key and resolved_key.startswith("your_hindsight_"):
            resolved_key = None
        self.api_key = resolved_key
        self.bank_id = bank_id or HINDSIGHT_BANK_ID

        if client is not None:
            self.client = client
        else:
            self.client = Hindsight(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=timeout,
            )

    def close(self) -> None:
        if hasattr(self.client, "close"):
            self.client.close()

    def initialize_bank(self) -> Dict[str, Any]:
        """Create or configure the FeedbackIQ memory bank with domain missions."""
        profile = self.client.create_bank(
            bank_id=self.bank_id,
            name="FeedbackIQ Product Intelligence Memory",
            retain_mission=FEEDBACKIQ_RETAIN_MISSION,
            reflect_mission=FEEDBACKIQ_REFLECT_MISSION,
            enable_observations=True,
        )
        return {
            "bank_id": getattr(profile, "bank_id", self.bank_id),
            "status": "initialized",
        }

    def retain_insight(
        self,
        content: str,
        context: str = "feedbackiq_analysis",
        timestamp: Optional[str | datetime] = None,
        document_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Store a concise, high-value insight, digest, or product decision in Hindsight."""
        if not content or not content.strip():
            raise ValueError("Cannot retain empty content in Hindsight.")

        ts = timestamp or datetime.now(timezone.utc).isoformat()
        resp = self.client.retain(
            bank_id=self.bank_id,
            content=content.strip(),
            timestamp=ts,
            context=context,
            document_id=document_id,
            tags=tags,
            metadata=metadata,
        )
        return {
            "success": bool(getattr(resp, "success", True)),
            "bank_id": getattr(resp, "bank_id", self.bank_id),
            "items_count": int(getattr(resp, "items_count", 1)),
            "document_id": document_id,
            "context": context,
            "tags": tags or [],
        }

    def recall_context(
        self,
        query: str,
        max_tokens: int = 2048,
        budget: str = "mid",
        types: Optional[List[str]] = None,
        tags: Optional[List[str]] = None,
        top_k: int = 6,
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant historical memories using Hindsight's TEMPR recall engine."""
        if not query or not query.strip():
            return []

        resp = self.client.recall(
            bank_id=self.bank_id,
            query=query.strip(),
            types=types,
            max_tokens=max_tokens,
            budget=budget,
            tags=tags,
        )
        raw_results = getattr(resp, "results", None) or []
        formatted: List[Dict[str, Any]] = []
        for item in raw_results[:top_k]:
            formatted.append({
                "id": getattr(item, "id", None),
                "type": getattr(item, "type", "memory"),
                "text": getattr(item, "text", ""),
                "context": getattr(item, "context", None),
                "occurred_start": getattr(item, "occurred_start", None),
                "document_id": getattr(item, "document_id", None),
                "tags": getattr(item, "tags", None) or [],
            })
        return formatted

    def reflect_on_memory(
        self,
        query: str,
        context: Optional[str] = None,
        budget: str = "mid",
        include_facts: bool = True,
        tags: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Use Hindsight's reflect() to reason across accumulated memories and patterns."""
        if not query or not query.strip():
            raise ValueError("Reflect query cannot be empty.")

        resp = self.client.reflect(
            bank_id=self.bank_id,
            query=query.strip(),
            budget=budget,
            context=context,
            tags=tags,
            include_facts=include_facts,
        )
        based_on_raw = getattr(resp, "based_on", None) or []
        supporting_facts = []
        for fact in based_on_raw[:8]:
            if isinstance(fact, dict):
                supporting_facts.append(fact.get("text") or str(fact))
            else:
                supporting_facts.append(getattr(fact, "text", str(fact)))

        return {
            "bank_id": self.bank_id,
            "query": query.strip(),
            "reflection": getattr(resp, "text", ""),
            "supporting_facts": supporting_facts,
        }

    @staticmethod
    def format_recalled_memories(memories: List[Dict[str, Any]]) -> str:
        """Render recalled memories into a compact context block for the LLM system prompt."""
        if not memories:
            return ""
        lines = []
        for idx, mem in enumerate(memories, start=1):
            m_type = mem.get("type") or "memory"
            when = f" ({mem['occurred_start']})" if mem.get("occurred_start") else ""
            lines.append(f"{idx}. [{m_type}{when}] {mem.get('text', '').strip()}")
        return "\n".join(lines)

    def build_historical_seed_records(
        self,
        processed_dir: Optional[Path | str] = None,
    ) -> List[Dict[str, Any]]:
        """Distill Stage 4 analytics into concise, structured memory items (never raw CSV rows)."""
        proc_path = Path(processed_dir) if processed_dir is not None else PROCESSED_DATA_DIR
        enriched = proc_path / "enriched_customer_feedback.csv"
        cleaned = proc_path / "cleaned_customer_feedback.csv"
        fb_path = enriched if enriched.exists() else cleaned

        fb_df = pd.read_csv(fb_path, dtype={"product_version": str, "feedback_id": str})
        upd_df = pd.read_csv(
            proc_path / "cleaned_product_updates.csv",
            dtype={"product_version": str, "release_id": str},
        )
        act_df = pd.read_csv(
            proc_path / "cleaned_product_actions.csv",
            dtype={"action_id": str},
        )

        records: List[Dict[str, Any]] = []

        # 1. Monthly analytical digests (11 compact records instead of 1,200 raw rows)
        trends = get_sentiment_trends(fb_df, freq="M")
        for period_row in trends["periods"]:
            ym = period_row["period"]
            sub = fb_df[fb_df["year_month"] == ym]
            top_cats = get_top_complaints(sub, top_n=3)["categories"]
            top_str = ", ".join(
                f"{c['issue_category']} ({c['negative_count']} neg)" for c in top_cats
            )
            partial_note = " Note: partial month (ends Nov 26)." if period_row["is_partial_period"] else ""
            content = (
                f"Monthly feedback digest for {ym} (synthetic dataset): "
                f"{period_row['feedback_count']} total items ({period_row['daily_feedback_rate']}/day), "
                f"average rating {period_row['avg_rating']}/5, "
                f"{period_row['negative_pct']}% Negative / {period_row['positive_pct']}% Positive. "
                f"Top negative categories: {top_str}.{partial_note}"
            )
            records.append({
                "document_id": f"feedbackiq-monthly-digest-{ym}",
                "timestamp": f"{ym}-26T12:00:00Z",
                "context": "monthly_feedback_digest",
                "tags": ["monthly_digest", "analytics"],
                "metadata": {"period": ym, "source": "stage4_analytics"},
                "content": content,
            })

        # 2. Product release & action retrospectives (3 structured records)
        rel_comp = compare_before_after_update(fb_df, upd_df, act_df, window_days=60)
        for comp in rel_comp["comparisons"]:
            act = comp.get("related_action")
            action_str = (
                f" Follow-up action {act['action_id']} ({act['action_date']}): "
                f"{act['action_description']} [{act['status']}]."
                if act
                else ""
            )
            content = (
                f"Product release retrospective for {comp['release_id']} (version {comp['product_version']}, "
                f"released {comp['release_date']}), targeting {comp['target_issue_category']}: "
                f"'{comp['change_description']}'.{action_str} "
                f"In the 60-day observational window, {comp['target_issue_category']} negative complaint rate "
                f"changed from {comp['target_category_before']['negative_daily_rate']}/day before release "
                f"to {comp['target_category_after']['negative_daily_rate']}/day after release "
                f"({comp['target_deltas']['negative_daily_rate_pct_change']}%). "
                f"Observed direction: {comp['observed_direction']}. "
                "Limitation: observational correlation only, not proof of causation (synthetic data)."
            )
            records.append({
                "document_id": f"feedbackiq-release-retro-{comp['release_id']}",
                "timestamp": f"{comp['release_date']}T12:00:00Z",
                "context": "product_release_retrospective",
                "tags": ["product_release", "retrospective", comp["target_issue_category"].lower()],
                "metadata": {
                    "release_id": comp["release_id"],
                    "product_version": comp["product_version"],
                },
                "content": content,
            })

        # 3. Latest priority & emerging-issues snapshot (1 executive record)
        priority = calculate_priority_scores(fb_df, recent_days=60, baseline_days=120)
        emerging = detect_emerging_issues(fb_df, recent_days=60, baseline_days=120)
        top_prio = ", ".join(
            f"#{p['rank']} {p['issue_category']} (score {p['priority_score']}, {p['priority_tier']})"
            for p in priority["priorities"][:4]
        )
        em_str = ", ".join(
            f"{e['issue_category']} ({e['daily_rate_pct_change']:+.1f}%)"
            for e in emerging["emerging_issues"]
        )
        end_date = emerging["windows"]["recent_end"]
        records.append({
            "document_id": f"feedbackiq-priority-snapshot-{end_date}",
            "timestamp": f"{end_date}T12:00:00Z",
            "context": "priority_and_emerging_snapshot",
            "tags": ["priority_report", "emerging_issues"],
            "metadata": {"as_of_date": end_date},
            "content": (
                f"Priority & emerging-issue snapshot as of {end_date} (synthetic dataset): "
                f"Top priorities are {top_prio}. "
                f"Emerging / accelerating complaint categories (recent 60d vs. 120d baseline): {em_str}."
            ),
        })

        return records

    def seed_historical_insights(
        self,
        processed_dir: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Initialize the Hindsight bank and retain all distilled historical summaries."""
        self.initialize_bank()
        records = self.build_historical_seed_records(processed_dir=processed_dir)
        retained = []
        for rec in records:
            res = self.retain_insight(
                content=rec["content"],
                context=rec["context"],
                timestamp=rec["timestamp"],
                document_id=rec["document_id"],
                tags=rec["tags"],
                metadata=rec["metadata"],
            )
            retained.append(res)
        return {
            "bank_id": self.bank_id,
            "seeded_records_count": len(retained),
            "document_ids": [r["document_id"] for r in retained],
        }
