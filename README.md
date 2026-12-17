# FeedbackIQ — AI-Powered Customer Feedback Analysis Agent

**Hack with Hyderabad 4.0** | Theme: *AI Agents That Learn Using Hindsight* | Problem Statement: *User Feedback Synthesizer*

FeedbackIQ is an end-to-end, modular customer feedback intelligence platform for e-commerce product teams. It ingests multi-channel feedback, runs leakage-safe NLP/ML models, computes deterministic trend & priority analytics, stores operational records in SQLite, orchestrates tool-calling analysis via **Groq**, and remembers distilled historical insights and product decisions across sessions and restarts using **Hindsight** persistent memory.

> **Data Provenance Notice:** The supplied dataset (`1,200` feedback records, `3` product updates, `3` product actions; `is_synthetic == True` for 100% of rows) is a **synthetic demonstration dataset**. Never present its values as real-world customer evidence. The ingestion layer (`src/data/loader.py`) supports column and channel aliasing so real customer review exports can be added seamlessly.

## System Architecture

```mermaid
flowchart LR
    A["Multi-Channel CSVs\n(App Store, Web, Support, Email, Social)"] --> B["Stage 2: Validation & Cleaning\nsrc/data + src/preprocessing"]
    B --> C["Stage 3: ML/NLP Pipeline\nTF-IDF + LogReg + KMeans"]
    C --> D["SQLite System of Record\ndata/feedbackiq.db"]
    D --> E["Stage 4: Deterministic Analytics\nKPIs, Trends, Emerging, Priority, Releases"]
    E --> F["Stage 5: Groq Tool-Calling Agent\nopenai/gpt-oss-120b + 8 Tools"]
    G["Stage 6: Hindsight Persistent Memory\nRetain · Recall · Reflect"] <--> F
    E --> H["Stage 7: Streamlit Dashboard\n4 Interactive Tabs + Live Traces"]
    F --> H
```

## Key Verified Findings (Synthetic Dataset)

- **Volume & Sentiment:** 1,200 feedback items across 248 unique customers (`2026-01-01` to `2026-11-26`); average rating **2.44 / 5**; **74.25% Negative** (891), 13.50% Positive (162), 12.25% Neutral (147); **54.17%** unresolved backlog.
- **Top Priority Issues (0–100 Composite Score):**
  1. **Delivery** — **74.80** (`P0 - Critical`), 264 negative items, **+35.48%** recent velocity
  2. **App Performance** — **58.15** (`P1 - High`), 132 negative items, **+37.50%** recent velocity
  3. **Pricing & Offers** — **47.56** (`P2 - Medium`), lowest avg rating (**1.65 / 5**), -17.95% velocity
  4. **Search & Discovery** — **44.22** (`P2 - Medium`), fastest relative acceleration (**+44.44%**)
  5. **Payment** — **44.04** (`P2 - Medium`), 122 negative items, strongly declining (**-47.06%** velocity)
- **Observational Release Comparisons (60-day pre/post windows — correlation only, not causation):**
  - `REL001` (`v2.1`, Mar 31, Payment): `0.583 → 0.533` neg/day (`-8.57%` immediate 60d; steeper decline in H2)
  - `REL002` (`v2.2`, Jul 9, Delivery): `0.550 → 1.000` neg/day (`+81.82%` increase post-release)
  - `REL003` (`v2.3`, Sep 17, App Performance): `0.450 → 0.500` neg/day (`+11.11%` post-release)
- **ML/NLP Evaluation Honesty:** Chronological 80/20 issue accuracy is `1.00` only because the synthetic dataset repeats 40 unique phrases (5 per category). Under leakage-free 5-fold `StratifiedGroupKFold` (0% phrase overlap), unseen-phrase issue accuracy is `52.09%` (`0.4284` Macro F1) and text-only sentiment accuracy is `74.26%` (`88.75%` chronological).

## Setup & Installation

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (never commit .env!)
cp .env.example .env
# Edit .env and add your GROQ_API_KEY and Hindsight settings
```

### Hindsight Backend Setup (Choose One)

- **Option A — Hindsight Cloud (Recommended for Hackathons):** Set `HINDSIGHT_API_URL=https://api.hindsight.ai` and `HINDSIGHT_API_KEY=<your-key>` in `.env`.
- **Option B — Self-Hosted Local Server:**
  ```bash
  pip install hindsight-api
  export HINDSIGHT_API_LLM_PROVIDER=groq
  export HINDSIGHT_API_LLM_API_KEY=<your-groq-key>
  hindsight-api  # Starts at http://localhost:8888
  ```

## Running the Full Pipeline & App

```bash
# 1. Stage 2: Clean & validate raw CSVs
PYTHONPATH=. python3 -m src.preprocessing.cleaner

# 2. Stage 3: Train, evaluate, and save reusable ML/NLP models
PYTHONPATH=. python3 -m src.ml.pipeline

# 3. Stage 4: Compute analytics & export Plotly HTML charts
PYTHONPATH=. python3 -m src.analysis.pipeline

# 4. Initialize SQLite database
PYTHONPATH=. python3 -m src.database.repository

# 5. Run the complete automated test suite
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 6. Launch the Streamlit application
streamlit run app.py
```
<img width="604" height="451" alt="image" src="https://github.com/user-attachments/assets/8a7a8470-6916-47fe-aff4-963e3dd4b2e6" />
<img width="602" height="461" alt="image" src="https://github.com/user-attachments/assets/e6e82965-0a97-4321-a521-eb7183454761" />

## Live Hackathon Demo Scenarios

1. **Executive & Emerging Issues Walkthrough (Tabs 1 & 2):** Show `1,200` total feedback, Delivery at `P0 Critical (74.80)`, the partial-month amber caveat on `2026-11`, and the 4 emerging categories.
2. **Honest Release Impact Analysis (Tab 3):** Compare `REL001 (Payment)` vs. `REL002 (Delivery, +81.8%)` and highlight the explicit correlation-vs-causation limitation callout.
3. **Grounded Tool-Calling Agent (Tab 4):** Ask *"What are customers complaining about most, and which issues should our product team prioritize?"* — open the **Tools Executed** expander to prove every figure comes from deterministic Python functions, not LLM guesses.
4. **Live Hindsight Memory & Restart Proof (CLI or Tab 4):**
   ```bash
   # Process 1: Seed 15 distilled insights + retain a Q4 product decision, then exit
   PYTHONPATH=. python3 -m src.memory.demo_persistence --phase seed

   # Process 2 (fresh process after restart): Recall & Reflect from Hindsight
   PYTHONPATH=. python3 -m src.memory.demo_persistence --phase verify
   ```
   Then ask in Streamlit Tab 4: *"What did you learn from previous feedback analyses, and what did the product team decide for v2.4?"* and open the **Hindsight Memory Trace** expander.

## Analytical & Engineering Limitations

- **Correlation vs. Causation:** Observational pre/post release comparisons do not control for seasonality, carrier outages, order volume, or channel mix.
- **Partial Final Month:** `2026-11` ends on November 26 (26 days); daily-rate normalization is used to prevent false drops.
- **Synthetic Data Scope:** 40 unique feedback phrases and 92 rows where 4–5 star ratings pair with negative complaint text (`rating_sentiment_mismatch == True`).


**BUILT BY TEAM ICON**
1. Ch. Sandeep	
2. K. Aravind Kumar	
3. K. Sai Tharun	
4. Saathvic Balabadra	
5. Kelu Charan Nayak	
