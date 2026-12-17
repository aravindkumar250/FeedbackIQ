"""Centralized configuration and schema contracts for FeedbackIQ."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Project directory layout
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = Path(os.environ.get("FEEDBACKIQ_RAW_DIR", DATA_DIR / "raw"))
PROCESSED_DATA_DIR = Path(
    os.environ.get("FEEDBACKIQ_PROCESSED_DIR", DATA_DIR / "processed")
)
MODELS_DIR = Path(os.environ.get("FEEDBACKIQ_MODELS_DIR", PROJECT_ROOT / "models"))
REPORTS_DIR = Path(os.environ.get("FEEDBACKIQ_REPORTS_DIR", PROJECT_ROOT / "reports"))

# Groq LLM & Agent configuration (never hardcode API keys)
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_FALLBACK_MODEL = os.environ.get("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b")
AGENT_MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "5"))
AGENT_TEMPERATURE = float(os.environ.get("AGENT_TEMPERATURE", "0.1"))

# Hindsight Persistent Memory configuration
HINDSIGHT_API_URL = os.environ.get("HINDSIGHT_API_URL", "http://localhost:8888")
HINDSIGHT_API_KEY = os.environ.get("HINDSIGHT_API_KEY", "") or None
HINDSIGHT_BANK_ID = os.environ.get("HINDSIGHT_BANK_ID", "feedbackiq-product-memory")
HINDSIGHT_ENABLED = os.environ.get("HINDSIGHT_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)

# Default input filenames
FEEDBACK_FILENAME = "feedbackiq_customer_feedback.csv"
PRODUCT_UPDATES_FILENAME = "feedbackiq_product_updates.csv"
PRODUCT_ACTIONS_FILENAME = "feedbackiq_product_actions.csv"

# Required columns for core ingestion (minimum contract so real datasets also work)
REQUIRED_FEEDBACK_COLUMNS = [
    "feedback_id",
    "feedback_date",
    "source",
    "feedback_text",
]

OPTIONAL_FEEDBACK_DEFAULTS = {
    "customer_id": "Unknown",
    "product_area": "Unknown",
    "product_version": "Unknown",
    "issue_category": "Unclassified",
    "sentiment_label": "Unknown",
    "priority_label": "Unknown",
    "resolution_status": "Open",
    "is_synthetic": False,
}

REQUIRED_UPDATES_COLUMNS = [
    "release_id",
    "release_date",
    "product_version",
    "change_description",
    "target_issue_category",
]

REQUIRED_ACTIONS_COLUMNS = [
    "action_id",
    "action_date",
    "issue_category",
    "action_description",
    "status",
]

# Canonical channel names (supports normalizing real-world review exports later)
CHANNEL_ALIASES = {
    "app store": "App Store Review",
    "app store review": "App Store Review",
    "app_store": "App Store Review",
    "play store": "App Store Review",
    "website": "Website Feedback",
    "website feedback": "Website Feedback",
    "web form": "Website Feedback",
    "support": "Support Ticket",
    "support ticket": "Support Ticket",
    "ticket": "Support Ticket",
    "email": "Email Survey",
    "email survey": "Email Survey",
    "survey": "Email Survey",
    "social": "Social Media",
    "social media": "Social Media",
    "twitter": "Social Media",
    "x": "Social Media",
}

VALID_SENTIMENTS = {"Negative", "Neutral", "Positive", "Unknown"}
VALID_PRIORITIES = {"High", "Medium", "Low", "Unknown"}
VALID_RESOLUTION_STATUSES = {"Open", "In Progress", "Resolved", "Closed", "Unknown"}
RATING_MIN = 1
RATING_MAX = 5

# Column aliases so external/real review CSVs can map cleanly into the FeedbackIQ schema
FEEDBACK_COLUMN_ALIASES = {
    "id": "feedback_id",
    "review_id": "feedback_id",
    "user_id": "customer_id",
    "date": "feedback_date",
    "created_at": "feedback_timestamp",
    "timestamp": "feedback_timestamp",
    "channel": "source",
    "platform": "source",
    "text": "feedback_text",
    "review_text": "feedback_text",
    "comment": "feedback_text",
    "version": "product_version",
    "app_version": "product_version",
    "score": "rating",
    "stars": "rating",
    "category": "issue_category",
    "sentiment": "sentiment_label",
}
