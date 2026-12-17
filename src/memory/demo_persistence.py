"""Two-process restart demonstration proving real Hindsight persistence across restarts.

Usage:
  1. Start Hindsight locally (`hindsight-api`) or configure Hindsight Cloud in `.env`.
  2. Run Phase 1 (writes historical digests + a product decision, then exits process):
       PYTHONPATH=. python3 -m src.memory.demo_persistence --phase seed
  3. Run Phase 2 in a brand-new Python process (proves persistence across restart):
       PYTHONPATH=. python3 -m src.memory.demo_persistence --phase verify
"""

from __future__ import annotations

import argparse
import json

from src.memory.hindsight_manager import HindsightMemoryManager


def run_seed_phase(manager: HindsightMemoryManager) -> None:
    print(f"[Phase 1: SEED] Connecting to Hindsight at {manager.base_url} (bank='{manager.bank_id}')...")
    seed_summary = manager.seed_historical_insights()
    print(f"Seeded {seed_summary['seeded_records_count']} distilled historical insights.")

    # Retain an interactive product-team decision to verify cross-restart recall
    decision_res = manager.retain_insight(
        content=(
            "Product team decision (Q4 review): Prioritize Delivery tracking reliability "
            "and carrier SLA alerts for release v2.4 after observing Delivery complaints "
            "rose +81.8% post-REL002 (correlational)."
        ),
        context="product_team_decision",
        document_id="feedbackiq-decision-q4-delivery-v24",
        tags=["product_decision", "delivery", "roadmap"],
        metadata={"owner": "product_team", "target_release": "2.4"},
    )
    print("Retained product team decision:", json.dumps(decision_res, indent=2))
    print("\n[Phase 1 COMPLETE] Process exiting. All Python RAM objects are now destroyed.")


def run_verify_phase(manager: HindsightMemoryManager) -> None:
    print(f"[Phase 2: VERIFY AFTER RESTART] Fresh Python process connected to {manager.base_url}...")

    recalled = manager.recall_context(
        query="What happened with Delivery complaints after REL002 and what did the product team decide for v2.4?",
        top_k=5,
    )
    print(f"\n--- Recalled {len(recalled)} memories from Hindsight ---")
    for idx, mem in enumerate(recalled, start=1):
        print(f"  {idx}. [{mem['type']}] {mem['text']}")

    reflected = manager.reflect_on_memory(
        query="What has FeedbackIQ learned from previous feedback analyses and product releases, and what should the team focus on next?",
        context="Preparing for weekly product leadership review",
        budget="mid",
        include_facts=True,
    )
    print("\n--- Hindsight Reflect Synthesis ---")
    print(reflected["reflection"])
    if reflected["supporting_facts"]:
        print(f"\nGrounded on {len(reflected['supporting_facts'])} supporting memory facts.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Hindsight persistence across process restarts.")
    parser.add_argument(
        "--phase",
        choices=["seed", "verify"],
        required=True,
        help="'seed' populates Hindsight and exits; 'verify' runs in a fresh process to prove persistence.",
    )
    args = parser.parse_args()

    manager = HindsightMemoryManager()
    try:
        if args.phase == "seed":
            run_seed_phase(manager)
        else:
            run_verify_phase(manager)
    finally:
        manager.close()


if __name__ == "__main__":
    main()
