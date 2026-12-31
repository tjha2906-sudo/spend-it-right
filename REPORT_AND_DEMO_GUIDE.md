# Spend It Right — 5-Page PDF Report Draft & 2-Minute Demo Script

> Copy these sections into your PDF layout (Google Docs / Canva / Overleaf) — all numbers come directly from `models/proof_checks_report.json` and our live runs. Remember: **zero real creator names** and **label every simulated figure**.

---

## Part A: 5-Page Report Draft

### Page 1 — Problem, Core Idea & AI-Native Design
- **Title:** *Spend It Right: An AI-Native Creator Campaign Co-Pilot*
- **The Problem:** Brand managers spend lakhs on creators before knowing whether content will land. Relying on follower counts ignores who is still paying attention, which topics are peaking, and whose numbers look anomalous.
- **Our Approach:** Replace search forms and static spreadsheets with a single plain-language goal box.
  - Manager writes: *"We are launching a sunscreen for college students and we have ₹10 lakh."*
  - Three ML agents work behind the scenes; the manager sees **one unified recommendation**, settles disagreements transparently, asks *"Why not…?"*, cuts the budget to `₹6,00,000`, and approves.
- **Hard Guardrail ("Never Invent Numbers"):** Gemini (`gemini-3.5-flash-lite`) handles words only. Pure Python handles budgets, scoring, and allocation. `brain/number_guard.py` verifies every number in Gemini's replies against the plan JSON and falls back to a deterministic Python template on mismatch. *(Real catch during testing: our guard rejected a hallucinated `10,000,000` when the budget was `1,000,000`.)*

### Page 2 — Data, Privacy & System Architecture
- **Dataset:** Public YouTube Data API v3 statistics fetched on `2026-12-28`, filtered to **166 Indian beauty channels** and **14,030 cleaned videos** (`>= 30 days` old so views had time to stabilize), plus anonymized companion files from `scripts/build_activity_data.py`: `creator_activity.csv` (lifetime uploads & recency: `152` active, `6` slowing, `8` dormant) and `recent_dec_titles.csv` (`2,427` Dec 2026 `<30d` upload titles/timestamps only — zero unstabilized views).
- **Privacy & Ethics:** All creators are anonymized (`C001`–`C166`). No creators were contacted. Auditor flags (including dormancy checks) are framed strictly as *"worth checking before paying"*, never accusations.
- **Simulated Figures:** Public data has no rate cards. Prices are clearly marked **SIMULATED**: `₹0.10 per subscriber per post`, minimum `₹5,000`, rounded to the nearest `₹1,000`.
- **Three Specialist Agents:**
  1. **Trend Scout (`statsmodels` Holt damped trend + Dec 2026 posting volume):** Forecasts 2 months ahead on 24 months of normalized `log1p(views)` attention share per topic (cancelling out video-age bias and damping viral outliers), blended 75/25 with Dec 2026 title-volume share change (zero view counts used from `<30d` posts).
  2. **Influencer Intel (Direct + Residual `LightGBM` quantile ensemble):** 50/50 ensemble of Direct (`log1p(views)`) and Residual (`log1p(views) - fmt_rec20_med`) LightGBM models (`alpha = 0.10, 0.50, 0.90`) trained on **38 strictly causal pre-publish features** (`fmt_rec20_med`, `fmt_rec20_std`, `creator_iqr`, `recent_form_5`, `recent_form_10`, `fmt_recent_form_5`, `log_seconds`, `days_since_prev_post`, `prior_med_er`, `momentum`, etc.). Calibrated via **Conformalized Quantile Regression (CQR)** on a held-out calibration window.
  3. **Campaign Auditor (`scikit-learn` + activity check):** `IsolationForest` (`contamination = 0.12`, 200 trees) on 5 scaled behavioral features (hidden likes excluded from ER/comment-to-like and imputed with peer medians so hidden likes don't drown out real anomalies) + `TfidfVectorizer` / `OneVsRestClassifier(LogisticRegression)` content tagger + deterministic dormancy check (`>60d` inactive flagged with last-post recency).
- **Conflict Resolution Rules (`brain/resolver.py`):** When Trend Scout sees a rising topic (`+10%` or higher, `trend_boost >= 1.05`) and Campaign Auditor flags an unusual pattern (e.g., `270x` view spike, low ER, or `>60d` dormant), the creator is placed in **cautious mode**: scored on `p10` (low end) instead of `p50`, capped at `10%` of budget, and marked for manual review.

### Page 3 — Proof Checks 1, 2 & 3 (Strict Time Split)
- **Zero-Leakage Time Split (cutoff `2026-10-21`):**
  - `train_fit`: **9,540** posts (`< 2026-09-29`)
  - `val_cal`: **1,684** posts (`2026-09-29` to `2026-10-21`, used solely for CQR `cal_delta = +0.1865`)
  - `test`: **2,806** completely untouched future posts (`>= 2026-10-21`)
  - **Disclosure:** `subscribers` and `lifetime_uploads` were fetched on `2026-12-28` (not at publish time), so both are **excluded** from all LightGBM features.

| Dataset | Model | RMSLE ↓ | MAE log10 ↓ (Factor) | MdAPE ↓ | Spearman ↑ |
|---|---|---:|---:|---:|---:|
| All test (`n=2,806`) | **Direct+Residual LightGBM (ours)** | **1.2778** | **0.3857** (2.43×) | **59.8%** | **0.7816** |
| All test (`n=2,806`) | Creator Recent Average | 1.3213 | 0.4062 (2.55×) | 64.7% | 0.7562 |
| Warm `>=3` prior (`n=2,782`) | **Direct+Residual LightGBM (ours)** | **1.2750** | **0.3849** (2.43×) | **59.9%** | **0.7825** |
| Warm `>=3` prior (`n=2,782`) | Creator Recent Average | 1.3181 | 0.4053 (2.54×) | 64.7% | 0.7571 |
| 40-post sample | **Direct+Residual LightGBM (ours)** | **1.2730** | **0.4398** (2.75×) | **78.1%** | **0.7484** |
| 40-post sample | Creator Recent Average | 1.4687 | 0.4875 (3.07×) | 84.2% | 0.6361 |
| 40-post sample | Gemini LLM (`gemini-3.5-flash-lite`) | 1.5395 | 0.5225 (3.33×) | 93.5% | 0.6091 |

- **Proof Check 3 — 80% Confidence Range Calibration:**
  - **Overall (`n=2,806`):** Raw `74.3%` → **CQR `81.1%`** (median `p90/p10` ratio `16.61×`)
  - **Shorts (`n=2,563`):** Raw `74.6%` → **CQR `81.3%`** (median `p90/p10` ratio `16.76×`)
  - **Long-form (`n=243`):** Raw `72.0%` → **CQR `79.0%`** (median `p90/p10` ratio `14.27×`)

### Page 4 — Proof Check 4 (Realized Plan Test) & Conflict Example
- **Setup:** Budget `₹10,00,000`, `147` creators with history before `2026-10-21` and real posts after `2026-10-21`, identical simulated prices (`₹0.10/sub`, min `₹5,000`).

| Strategy | Creators / Posts | Spent (sim.) | Realized Median Views (per ₹1k) | Realized Mean Views (per ₹1k) |
|---|---:|---:|---:|---:|
| **Our Trained Planner** | 18 / 36 | ₹997,000 | **8,486,598** (**8,512.1**) | **28,429,308** (**28,514.9**) |
| Most-Followed Baseline | 7 / 7 | ₹1,000,000 | 1,484,042 (1,484.0) | 14,286,211 (14,286.2) |
| **Lift** | — | — | **+473.6%** | **+99.6%** |

*(Why such a large lift? Market pricing charges heavily for subscriber count, so backing 18 high-value micro/mid creators across 36 posts outperforms concentrating ₹10L on 7 giant channels whose recent view-to-subscriber ratio is lower.)*

- **How Agent Disagreement Works:** Include a screenshot of the yellow **Agent Disagreements & Resolutions** card from Streamlit (e.g., rising `skincare routine` vs `IsolationForest` flagging a `270×` view spike / unusual ER → scored on `p10`, capped at `10%`).

### Page 5 — Honest Failure Cases, Limitations & Next Steps
- **Where the Model Fails:**
  - *Extreme viral Shorts:* e.g. `C151` (pred `12,575`, range `4,716–67,801`, actual `55,011,611`) and `C067` (pred `11,331`, actual `22,034,242`). Pre-publish metadata cannot foresee algorithmic viral breakouts.
  - *Cold-start / sharp drops:* e.g. `C029` (1 prior post: pred `15,061`, actual `137`) and `C141` (pred `105,407`, actual `1,165`).
- **Key Limitations:**
  1. `subscribers` and `lifetime_uploads` were fetched once on `2026-12-28` (used only for simulated pricing, tier/profile display, and metadata — never as LightGBM features).
  2. `views` are cumulative totals up to `2026-12-28` (all videos in training are >= 30 days old, but older videos have had longer to accumulate views).
  3. Prices are simulated, not real agency quotes.
  4. Range width (`~16.6×` `p90/p10`) is intentionally wide for YouTube Shorts because Short views are heavily skewed — summing individual `p10`/`p90` values produces a cautious aggregate range, not a true joint 10th percentile.
  5. `likes` are hidden on ~7.7% of posts (some channels hide 70–100%), limiting engagement verification on those channels.

---

## Part B: 2-Minute Demo Video Script (Screen Record Streamlit)

| Time | What's on screen | What you say (keep it crisp) |
|---|---|---|
| **0:00 – 0:20** | Streamlit `Campaign Co-Pilot` tab, click **"Try vague goal (no budget)"** | "Brands waste lakhs guessing on follower counts. With Spend It Right, a manager just states a goal — no filter forms. If a budget is missing, it asks only the one question that changes the plan." |
| **0:20 – 0:45** | Click **"Try demo: Sunscreen launch (₹10L)"** — show KPI cards + Number Guard badge | "With a ₹10 lakh sunscreen launch for college students, Gemini parses topics and avoids, while three trained ML agents build the plan. Every rupee and view comes from Python and our models — verified by Number Guard." |
| **0:45 – 1:10** | Scroll to **Agent Disagreements & Resolutions** card | "Here's where agents disagree: Trend Scout sees skincare rising, but Campaign Auditor's Isolation Forest flagged unusual spikes. Instead of accusing anyone of fraud, the resolver moves them to cautious mode — low-end scoring and a 10% cap until checked." |
| **1:10 – 1:35** | Click **"Why not the most followed?"** then **"Cut budget to ₹6,00,000"** | "Managers can push back in plain English. It explains why the biggest creator was skipped, then re-optimizes instantly for ₹6 lakh with a live before-and-after diff." |
| **1:35 – 1:55** | Switch to **`Model Proof & Honesty`** tab | "On 2,806 untouched future posts, our Direct+Residual LightGBM ensemble beat both the creator recent average and Gemini guessing, hit 81.1% coverage on our 80% range (tightened to 16.6×), and delivered +473.6% more realized median views per ₹1,000 than picking the most-followed creators — plus we honestly show every viral miss." |
| **1:55 – 2:00** | Back to Co-Pilot, click **"Approve this plan"** | "Clear goal, honest math, confident decision." |
