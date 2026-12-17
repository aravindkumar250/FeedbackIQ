# FeedbackIQ Hackathon Dataset

## Files
- `feedbackiq_customer_feedback.csv`: 1,200 synthetic customer-feedback records.
- `feedbackiq_product_updates.csv`: product release events and the issue category each release targets.
- `feedbackiq_product_actions.csv`: product actions and monitoring notes.

## Important data-provenance note
This is a **synthetic, hackathon-ready demonstration dataset**, not real customer data and not a scraped Kaggle dataset. All records are generated for prototyping. Do not present the values as real-world evidence.

## Intended use
Build a customer-feedback intelligence pipeline:
1. Validate and preprocess feedback text.
2. Train/evaluate sentiment or issue-category classifiers (use `sentiment_label` and `issue_category` as demonstration labels; split by time to avoid leakage).
3. Analyze category and sentiment trends over time.
4. Join product updates to feedback by date/category to create before/after analyses.
5. Retain concise historical summaries/events in Hindsight; keep raw records in a database/CSV.
6. Ask the agent questions requiring recall of previous periods and product changes.

## Columns in feedback CSV
- `feedback_id`: unique feedback identifier.
- `customer_id`: synthetic customer identifier.
- `feedback_date`, `feedback_timestamp`: date/time of feedback.
- `source`: channel (app store, website, support ticket, email survey, social media).
- `product_area`: area being discussed.
- `product_version`: version used by the customer.
- `rating`: 1–5 rating.
- `feedback_text`: review or complaint text.
- `issue_category`: synthetic ground-truth issue category.
- `sentiment_label`: synthetic ground-truth sentiment label.
- `priority_label`: synthetic priority label.
- `resolution_status`: synthetic ticket status.
- `is_synthetic`: always True.

## Limitations
The feedback text uses a controlled phrase bank, so it is suitable for building and demonstrating the workflow, not for claiming model generalization. For a stronger final project, add a separately sourced real public review dataset, retain its source/license information, and clearly distinguish real from synthetic records. The generated labels are for prototyping and should be audited before use as model ground truth.
