# Spend It Right — Audit & Edge-Case Report

Scope: all 12 sections of the requested matrix, plus remediation of every confirmed bug (`BUG-01` through `BUG-20`). No production data or trained model artifacts were modified (`clean_videos.csv`, `creator_activity.csv`, `recent_dec_titles.csv`, `models/*.pkl`, `models/proof_checks_report.json`), and `config.py` was never opened or logged.

## 1. Test results (post-fix)

Run: `python -m pytest -v -p no:cacheprovider --no-header -rA` (offline, Gemini mocked/blocked by an autouse fixture; `@pytest.mark.live_llm` tests are skipped unless `--run-live-llm`).

| | Initial audit | After fixes |
|---|---|---|
| Test modules | 14 (`tests/test_01` … `test_14`) + `conftest.py` | 14 (`tests/test_01` … `test_14`) + `conftest.py` |
| Passed | 236 | **261** |
| Failed | 0 | **0** |
| Skipped | 1 (`live_llm` smoke test) | **1** (`live_llm` smoke test) |
| xfailed (strict) | 21 (confirmed bugs) | **0** (all converted to strict passing regression tests) |
| Warnings | 0 | **0** |
| Duration | 113.24 s | **62.82 s** |

## 2. Bug status summary (all fixed)

### High

| ID | Status | Location | Root cause & fix |
|---|---|---|---|
| BUG-01 | **Fixed** | `brain/goal_parser.py` | Expanded `_PRICE_CUE_RE` and added minimum score filtering (`min_score = 1` for bare numbers, `0` otherwise) so product prices (`under ₹499`, `priced at Rs 499`) and audience sizes (`50k college students`) are dropped and return `None` → `needs_input`. |
| BUG-04 | **Fixed** | `brain/pushback.py` | `change_goal` now resolves budget via `_resolve_new_budget()` and rejects `<= 0` before mutating `s.budget` or `s.goal`. |
| BUG-05 | **Fixed** | `brain/pushback.py` | Fallback classifier checks `approve` with word boundaries and a negation guard (`not|don't|cannot|can't|never|no|reject`), so `"I do not approve"`, `"don't approve this plan"`, and `"Disapprove"` never approve. |

### Medium

| ID | Status | Location | Root cause & fix |
|---|---|---|---|
| BUG-02 | **Fixed** | `brain/goal_parser.py` | Normalizes Devanagari units (`करोड़`/`करोड`/`करोड़`, `लाख`, `हज़ार`/`हजार`) before regex parsing so `"₹6 लाख"` parses as `600000`. |
| BUG-03 | **Fixed** | `brain/pushback.py` | Added `_resolve_new_budget()` to detect relative adjustments (`cut/reduce/... by X`, `increase/raise/... by X`) and compute deltas instead of overwriting with an absolute value. |
| BUG-06 | **Fixed** | `brain/pushback.py` | Fallback classifier uses `\b(?:add|include)\b` and `\b(?:drop|remove|exclude|without)\b` so `"added"` and `"address"` do not trigger `include`. |
| BUG-07 | **Fixed** | `brain/pushback.py` | Fallback classifier checks `\bwhy\s+not\b` before `change_goal` and `change_budget`, so `"Why not C003 given a 6 lakh budget?"` stays `why_not`. |
| BUG-08 | **Fixed** | `brain/explainer.py` | Empty or whitespace-only Gemini replies (e.g., safety blocks / `resp.text is None`) are rejected and fall back to the deterministic template instead of passing Number Guard. |
| BUG-09 | **Fixed** | `brain/pushback.py` | `include` checks affordability (`price > s.budget`) before adding to `s.include` and also discards/reports any forced include that cannot fit after `make_plan()`. |
| BUG-10 | **Fixed** | `brain/pushback.py` | Added `_extract_creator_ops()` and `_apply_creator_ops()` so compound messages (e.g. `"Cut the budget to ₹6 lakh and drop C001"`) apply secondary creator and budget operations in the same turn. |
| BUG-11 | **Fixed** | `ui/app.py` | `send_pushback()` refreshes `st.session_state.explanation = res["answer"]` whenever a re-plan returns a `diff`, preventing a stale briefing box. |
| BUG-12 | **Fixed** | `brain/number_guard.py` | Replaced blind factor whitelisting with unit-aware token parsing (`k`, `lakh`, `crore`, `M`, `B`, `%`). Bare numbers never match scaled facts (`"1,000"` rejected against `1,000,000`), while unit-scaled and percentage displays support proper rounding (`allow_int_round=True` only for scaled units and `%`). |

### Low

| ID | Status | Location | Root cause & fix |
|---|---|---|---|
| BUG-13 | **Fixed** | `brain/data.py` | `tier(NaN)` / `tier(None)` returns `"micro"` instead of falling through to `"macro"`. |
| BUG-13b | **Fixed** | `brain/explainer.py`, `ui/app.py` | Both `rupees()` and `fmt_inr()` guard against `None`/`NaN` (returning `"n/a"`) and round consistently with `int(round(...))`. |
| BUG-14 | **Fixed** | `brain/pushback.py` | Replaced `_CODE` with a creator-code regex that ignores `"vitamin C 30 days"` while matching `C017`, `c17`, `C-7`, `C 007`, and `creator C 7`. |
| BUG-15 | **Fixed** | `brain/data.py`, `models/features.py` | `keyword_mask(..., boundary=True)` enforces a left word boundary by default so `"tan"` no longer matches `"instant"` while stems like `"moisturi"` still match `"moisturizer"`. `models/features.py` explicitly passes `boundary=False` to preserve feature parity with the shipped `.pkl` artifacts. |
| BUG-16 | **Fixed** | `brain/allocator.py` | `price_for()` uses standard half-up rounding to the nearest ₹1,000 (`65_000` → `₹7,000`) and returns `MIN_PRICE` for `None`/`NaN`/`<= 0`. |
| BUG-17 | **Fixed** | `brain/planner.py`, `agents/campaign_auditor.py` | Provenance label counts/dates (`_data_label()`) and dormancy reason date are derived dynamically from `data.activity_as_of()`, `data.videos()`, and `data.recent_dec_titles()`. |
| BUG-18 | **Fixed** | `brain/planner.py`, `main.py` | Full 32-hex UUID session IDs with `MAX_SESSIONS = 500` oldest-eviction; CORS defaults to localhost Streamlit origins via `CORS_ALLOW_ORIGINS`; `Field(max_length=...)` bounds added to API request schemas. |
| BUG-19 | **Fixed** | `brain/planner.py` | Declared `cand_scored: pd.DataFrame | None = None` on `Session` and guarded `s.cand["source"].iloc[0]` when the candidate pool is empty. |
| BUG-20 | **Fixed** | `brain/pushback.py` | `approve` refuses to approve an empty plan (`0` lines), leaving `approved=False` and returning `needs_input=True`. |

## 3. Model/ML observations (unchanged, verified)

- Zero-leakage holds: `subscribers`, `lifetime_uploads`, `fetched_at`, `days_since_publish` are excluded from `FEATURE_COLS`; mutating future views/likes/comments leaves earlier rows bit-identical; `build_next_post_features(cutoff=T)` uses `published_at < T` and matches `build_training_frame` on all history columns.
- Monotonic `0 <= p10 <= p50 <= p90` across all 166 real creators (raw, CQR, after topic lift and rounding).
- Every dormant (>60d) creator is flagged anomalous with non-accusatory wording; zero real YouTube channel IDs appear in any CSV, plan, card, conflict log, or explanation.
- `proof_checks_report.json` splits sum correctly, LightGBM beats baselines across all metrics (and Gemini on the 40-post sample if present), CQR calibrated coverage lies in `[0.75, 0.85]`, and realized lift vs. Most-Followed is positive.
- Production `models/features.py` keeps `boundary=False` so existing `.pkl` models retain exact train/serve feature parity until retrained.

## 4. Coverage map (matrix → tests)

1 data/privacy/leakage → `test_01`, `test_13`, `test_14` · 2 goal parser → `test_02`, `test_14` · 3 trend scout → `test_03`, `test_13` · 4 influencer intel → `test_04`, `test_13` · 5 auditor → `test_05`, `test_13` · 6 resolver → `test_06`, `test_13` · 7 allocator → `test_07`, `test_13`, `test_14` · 8 planner/session → `test_08`, `test_13`, `test_14` · 9 pushback → `test_09`, `test_14` · 10 number guard/explainer → `test_10`, `test_14` · 11 API → `test_11`, `test_14` · 12 UI + proof report → `test_12`, `test_14`.

## 5. How to run

```powershell
python -m pytest -v -p no:cacheprovider                # offline, deterministic (261 passed, 1 skipped)
python -m pytest --run-live-llm -m live_llm            # optional live Gemini smoke test (needs key in config.py)
```

**Final run:** 261 passed, 1 skipped, 0 failed, 0 xfailed, 0 warnings in 62.82 s (offline).
