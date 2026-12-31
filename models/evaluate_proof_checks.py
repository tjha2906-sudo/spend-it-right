"""Run all 4 mandatory proof checks on the strictly held-out future test set.

Proof Check 1: Time-split evaluation on later posts (with data-leakage disclosure).
Proof Check 2: Compare LightGBM against TWO baselines:
                 (a) Creator's own recent average (last 30 posts median)
                 (b) LLM (Gemini) asked to guess from the same pre-publish info (40-post sample)
Proof Check 3: 80% confidence interval calibration (raw vs CQR-calibrated, overall/Shorts/Long).
Proof Check 4: Plan test on later posts — our allocator vs most-followed creators,
               same budget & simulated prices, evaluated on REAL realized views.
Plus honest failure analysis (top 5 under- and over-predictions).

Run: python -m models.evaluate_proof_checks
"""
import json
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel
from scipy.stats import spearmanr

from brain import allocator, data, llm
from models.features import apply_defaults, build_next_post_features, build_training_frame
from models.train_influencer_intel import EVAL_PATH, predict_quantiles

REPORT_PATH = Path(__file__).resolve().parent / "proof_checks_report.json"


class LLMBatchItem(BaseModel):
    idx: int
    predicted_views: int


class LLMBatchResponse(BaseModel):
    predictions: list[LLMBatchItem]


def _metrics(y_true_views: np.ndarray, y_pred_views: np.ndarray) -> dict:
    yt = np.maximum(np.asarray(y_true_views, dtype=float), 1.0)
    yp = np.maximum(np.asarray(y_pred_views, dtype=float), 1.0)
    log_t = np.log1p(yt)
    log_p = np.log1p(yp)
    rmsle = float(np.sqrt(np.mean((log_p - log_t) ** 2)))
    mae_log10 = float(np.mean(np.abs(np.log10(yp) - np.log10(yt))))
    mdape = float(np.median(np.abs(yp - yt) / yt))
    sp = float(spearmanr(yt, yp).statistic)
    return {
        "n": int(len(yt)),
        "rmsle": round(rmsle, 4),
        "mae_log10": round(mae_log10, 4),
        "avg_factor_error": round(float(10 ** mae_log10), 2),
        "mdape": round(mdape, 4),
        "spearman": round(sp, 4),
    }


def _run_llm_baseline(sample_df: pd.DataFrame) -> tuple[np.ndarray | None, str]:
    """Ask Gemini to predict views for 40 test posts in 4 batches of 10 using pre-publish info only."""
    system = (
        "You are estimating YouTube video views for Indian beauty creators using ONLY the pre-publish "
        "information provided for each video. Return one realistic integer `predicted_views` per `idx`. "
        "Do not omit any idx."
    )
    preds: dict[int, float] = {}
    batch_size = 10
    rows = list(sample_df.reset_index(drop=True).iterrows())

    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        items = []
        for idx, r in chunk:
            items.append({
                "idx": int(idx),
                "creator_prior_median_views": int(round(np.expm1(r["prior_med_log_views"]))),
                "creator_recent5_median_views": int(round(np.expm1(r["prior_recent5_med_log_views"]))),
                "creator_prior_post_count": int(r["creator_prior_n"]),
                "format": "Short" if r["is_short"] >= 0.5 else "Long-form",
                "duration_seconds": int(r["seconds"]),
                "title": str(r["title"])[:100],
            })
        prompt = "Predict views for these videos:\n" + json.dumps(items, ensure_ascii=False)
        ok = False
        last_err = ""
        for attempt in range(4):
            try:
                res: LLMBatchResponse = llm.json_call(prompt, LLMBatchResponse, system, temperature=0.1)
                for item in res.predictions:
                    preds[int(item.idx)] = max(float(item.predicted_views), 1.0)
                ok = True
                time.sleep(1.0)
                break
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
                time.sleep(2.5 * (attempt + 1))
        if not ok:
            return None, f"Gemini unavailable on batch starting {start}: {last_err}"

    if len(preds) < len(sample_df):
        missing = len(sample_df) - len(preds)
        return None, f"Gemini returned incomplete predictions ({missing} missing)"

    arr = np.array([preds[i] for i in range(len(sample_df))], dtype=float)
    return arr, f"gemini ({llm.MODEL}) on {len(sample_df)} stratified test posts"


def main() -> None:
    if not EVAL_PATH.exists():
        raise FileNotFoundError("Run `python -m models.train_influencer_intel` first.")

    bundle = joblib.load(EVAL_PATH)
    cutoff: pd.Timestamp = bundle["cutoff"]
    defaults = bundle["global_defaults"]
    cal_delta = float(bundle["cal_delta"])

    vids = data.videos()
    df = build_training_frame(vids)
    test = df[df["published_at"] >= cutoff].copy().reset_index(drop=True)

    X_test = apply_defaults(test, defaults)
    y_test_log = test["log_views"].values
    y_test = test["views"].values.astype(float)

    # Raw & CQR-calibrated LightGBM predictions
    p10_raw, p50_raw, p90_raw = predict_quantiles(bundle, X_test, apply_cqr=False)
    p10_cal, p50_cal, p90_cal = predict_quantiles(bundle, X_test, apply_cqr=True)

    pred_lgb = np.expm1(p50_cal)
    pred_low_cal = np.expm1(p10_cal)
    pred_high_cal = np.expm1(p90_cal)

    # Baseline 1: Creator's recent 30-post median (fallback global train median)
    glob_med = defaults.get("_global_log_views_med", float(np.median(y_test_log)))
    b1_log = test["prior_recent30_med_log_views"].fillna(glob_med).values
    pred_b1 = np.expm1(b1_log)

    # Subset: creators with >= 3 prior posts
    warm = test["creator_prior_n"].values >= 3

    # ---------- Proof Check 1 ----------
    pc1_all = _metrics(y_test, pred_lgb)
    pc1_warm = _metrics(y_test[warm], pred_lgb[warm])

    # ---------- Proof Check 2 ----------
    b1_all = _metrics(y_test, pred_b1)
    b1_warm = _metrics(y_test[warm], pred_b1[warm])

    # Stratified 40-post sample for Baseline 2 (Gemini)
    pool = test[test["creator_prior_n"] >= 5].copy()
    pool["pred_lgb"] = pred_lgb[test["creator_prior_n"].values >= 5]
    pool["pred_b1"] = pred_b1[test["creator_prior_n"].values >= 5]
    shorts_p = pool[pool["is_short"] >= 0.5]
    long_p = pool[pool["is_short"] < 0.5]
    n_short = min(20, len(shorts_p))
    n_long = min(40 - n_short, len(long_p))
    sample_df = pd.concat([
        shorts_p.sample(n=n_short, random_state=42),
        long_p.sample(n=n_long, random_state=42),
    ]).reset_index(drop=True)

    print("Querying Gemini baseline on 40 held-out test posts (4 batches of 10)...")
    pred_llm, llm_status = _run_llm_baseline(sample_df)
    sample_compare = {
        "status": llm_status,
        "n_posts": int(len(sample_df)),
        "lightgbm": _metrics(sample_df["views"].values, sample_df["pred_lgb"].values),
        "recent_average": _metrics(sample_df["views"].values, sample_df["pred_b1"].values),
        "gemini_llm": _metrics(sample_df["views"].values, pred_llm) if pred_llm is not None else None,
    }

    # ---------- Proof Check 3 (80% Range Calibration) ----------
    def _cov(mask: np.ndarray) -> dict:
        raw_in = float(((y_test_log[mask] >= p10_raw[mask]) & (y_test_log[mask] <= p90_raw[mask])).mean())
        cal_in = float(((y_test_log[mask] >= p10_cal[mask]) & (y_test_log[mask] <= p90_cal[mask])).mean())
        ratio = float(np.median(pred_high_cal[mask] / np.maximum(pred_low_cal[mask], 1.0)))
        return {
            "n": int(mask.sum()),
            "raw_coverage": round(raw_in, 4),
            "calibrated_coverage": round(cal_in, 4),
            "median_width_ratio_p90_div_p10": round(ratio, 2),
        }

    is_short = test["is_short"].values >= 0.5
    pc3 = {
        "target_coverage": 0.80,
        "cqr_cal_delta_log": round(cal_delta, 4),
        "overall": _cov(np.ones(len(test), dtype=bool)),
        "shorts": _cov(is_short),
        "long_form": _cov(~is_short),
    }

    # ---------- Proof Check 4 (Plan vs Most-Followed on real later posts) ----------
    train_creators = set(vids.loc[vids["published_at"] < cutoff, "creator_id"].unique())
    test_creators = set(test["creator_id"].unique())
    common = sorted(train_creators & test_creators)

    next_feats = build_next_post_features(vids, keywords=None, cutoff=cutoff).loc[common]
    X_next = apply_defaults(next_feats, defaults)
    np10, np50, np90 = predict_quantiles(bundle, X_next, apply_cqr=True)

    subs_map = data.creators()["subscribers"]
    cand = pd.DataFrame({
        "views_p10": np.expm1(np10),
        "views_p50": np.expm1(np50),
        "views_p90": np.expm1(np90),
        "subscribers": subs_map.reindex(common).astype(float),
        "trend_boost": 1.0,
        "brand_fit": 1.0,
        "tier_match": True,
        "status": "ok",
        "status_reason": "",
        "topic": "all_beauty",
        "topic_label": "neutral",
        "topic_lift": 1.0,
        "topic_posts": next_feats["creator_prior_n"].astype(int),
    }, index=common)
    cand["tier"] = cand["subscribers"].apply(data.tier)
    cand["price"] = cand["subscribers"].apply(allocator.price_for)

    budget = 1_000_000
    our_lines, _ = allocator.allocate(cand, budget)
    base_lines = allocator.baseline_most_followed(cand, budget)

    real_med = test.groupby("creator_id")["views"].median()
    real_mean = test.groupby("creator_id")["views"].mean()

    def _eval_plan(lines: list[dict], default_posts: int = 1) -> dict:
        spent = sum(l["spend_inr"] for l in lines)
        med_total = 0.0
        mean_total = 0.0
        total_posts = 0
        for l in lines:
            cid = l["creator_id"]
            k = int(l.get("posts", default_posts))
            f = allocator._post_factor(k)
            total_posts += k
            med_total += float(real_med.get(cid, 0.0)) * f
            mean_total += float(real_mean.get(cid, 0.0)) * f
        return {
            "creators": len(lines),
            "posts": total_posts,
            "spent_inr": int(spent),
            "realized_views_median_basis": int(round(med_total)),
            "realized_views_mean_basis": int(round(mean_total)),
            "realized_median_views_per_1000_inr": round(med_total / max(spent, 1) * 1000, 1),
            "realized_mean_views_per_1000_inr": round(mean_total / max(spent, 1) * 1000, 1),
        }

    ours_eval = _eval_plan(our_lines)
    base_eval = _eval_plan(base_lines)
    lift_med = round(
        (ours_eval["realized_median_views_per_1000_inr"] / max(base_eval["realized_median_views_per_1000_inr"], 0.1) - 1) * 100,
        1,
    )
    lift_mean = round(
        (ours_eval["realized_mean_views_per_1000_inr"] / max(base_eval["realized_mean_views_per_1000_inr"], 0.1) - 1) * 100,
        1,
    )
    pc4 = {
        "budget_inr": budget,
        "price_label": allocator.PRICE_LABEL,
        "common_creators": len(common),
        "our_plan": ours_eval,
        "most_followed_baseline": base_eval,
        "views_per_1000_inr_lift_median_pct": lift_med,
        "views_per_1000_inr_lift_mean_pct": lift_mean,
    }

    # ---------- Honest Failure Analysis ----------
    err_df = pd.DataFrame({
        "creator_id": test["creator_id"],
        "is_short": test["is_short"].astype(bool),
        "prior_n": test["creator_prior_n"].astype(int),
        "actual_views": np.round(y_test).astype(int),
        "pred_low": np.round(pred_low_cal).astype(int),
        "pred_likely": np.round(pred_lgb).astype(int),
        "pred_high": np.round(pred_high_cal).astype(int),
        "log_error": y_test_log - p50_cal,  # positive = under-predicted, negative = over-predicted
    })

    def _pack_fail(row: pd.Series, kind: str) -> dict:
        note = "viral spike" if kind == "under" and row["actual_views"] > 10 * max(row["pred_likely"], 1) else (
            "cold-start / few prior posts" if row["prior_n"] < 5 else (
                "sharp drop vs recent history" if kind == "over" else "unexpected breakout"
            )
        )
        return {
            "creator_id": str(row["creator_id"]),
            "format": "Short" if row["is_short"] else "Long-form",
            "prior_posts": int(row["prior_n"]),
            "pred_low": int(row["pred_low"]),
            "pred_likely": int(row["pred_likely"]),
            "pred_high": int(row["pred_high"]),
            "actual_views": int(row["actual_views"]),
            "likely_reason": note,
        }

    top_under = [_pack_fail(r, "under") for _, r in err_df.sort_values("log_error", ascending=False).head(5).iterrows()]
    top_over = [_pack_fail(r, "over") for _, r in err_df.sort_values("log_error", ascending=True).head(5).iterrows()]

    report = {
        "split": {
            "cutoff_date": str(cutoff.date()),
            "train_fit_n": int(bundle["train_fit_n"]),
            "val_cal_n": int(bundle["val_cal_n"]),
            "test_n": int(len(test)),
            "total_n": int(bundle["total_n"]),
            "leakage_disclosure": (
                "`subscribers` was recorded on fetch date (2026-12-27), not when each video went live, "
                "so it is EXCLUDED from all LightGBM features. `views` are cumulative totals up to 2026-12-27 "
                "(all videos are >= 30 days old)."
            ),
        },
        "proof_check_1_time_split": {
            "all_test": pc1_all,
            "warm_creators_ge_3_prior": pc1_warm,
        },
        "proof_check_2_baselines": {
            "all_test_lightgbm_vs_recent_avg": {
                "lightgbm": pc1_all,
                "recent_average": b1_all,
            },
            "warm_creators_lightgbm_vs_recent_avg": {
                "lightgbm": pc1_warm,
                "recent_average": b1_warm,
            },
            "sample_40_posts_all_three": sample_compare,
        },
        "proof_check_3_calibration_80pct": pc3,
        "proof_check_4_plan_vs_most_followed": pc4,
        "honest_failures": {
            "top_5_under_predictions": top_under,
            "top_5_over_predictions": top_over,
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Pretty print summary
    print("\n" + "=" * 78)
    print("PROOF CHECKS SUMMARY (STRICT HELD-OUT FUTURE TEST SET)")
    print("=" * 78)
    print(f"Split cutoff: {report['split']['cutoff_date']} | train_fit={bundle['train_fit_n']:,} | val_cal={bundle['val_cal_n']:,} | test={len(test):,}")
    print("\n[1 & 2] All Test Posts (LightGBM vs Creator Recent Average):")
    print(f"  LightGBM       : RMSLE={pc1_all['rmsle']} | MAE_log10={pc1_all['mae_log10']} ({pc1_all['avg_factor_error']}x) | MdAPE={pc1_all['mdape']:.1%} | Spearman={pc1_all['spearman']}")
    print(f"  Recent Average : RMSLE={b1_all['rmsle']} | MAE_log10={b1_all['mae_log10']} ({b1_all['avg_factor_error']}x) | MdAPE={b1_all['mdape']:.1%} | Spearman={b1_all['spearman']}")
    print("\n[2b] 40-Post Stratified Sample (LightGBM vs Recent Average vs Gemini LLM):")
    print(f"  Status: {sample_compare['status']}")
    print(f"  LightGBM       : RMSLE={sample_compare['lightgbm']['rmsle']} | MAE_log10={sample_compare['lightgbm']['mae_log10']} ({sample_compare['lightgbm']['avg_factor_error']}x) | MdAPE={sample_compare['lightgbm']['mdape']:.1%} | Spearman={sample_compare['lightgbm']['spearman']}")
    print(f"  Recent Average : RMSLE={sample_compare['recent_average']['rmsle']} | MAE_log10={sample_compare['recent_average']['mae_log10']} ({sample_compare['recent_average']['avg_factor_error']}x) | MdAPE={sample_compare['recent_average']['mdape']:.1%} | Spearman={sample_compare['recent_average']['spearman']}")
    if sample_compare["gemini_llm"]:
        gm = sample_compare["gemini_llm"]
        print(f"  Gemini LLM     : RMSLE={gm['rmsle']} | MAE_log10={gm['mae_log10']} ({gm['avg_factor_error']}x) | MdAPE={gm['mdape']:.1%} | Spearman={gm['spearman']}")
    print("\n[3] 80% Confidence Range Calibration:")
    for seg in ("overall", "shorts", "long_form"):
        c = pc3[seg]
        print(f"  {seg:10s} (n={c['n']:4d}): raw={c['raw_coverage']:.1%} | CQR={c['calibrated_coverage']:.1%} | median p90/p10={c['median_width_ratio_p90_div_p10']}x")
    print("\n[4] Plan Test on Later Posts (₹10,00,000 budget, simulated prices):")
    print(f"  Our Plan       : {ours_eval['creators']} creators, {ours_eval['posts']} posts, spent ₹{ours_eval['spent_inr']:,} | median views={ours_eval['realized_views_median_basis']:,} ({ours_eval['realized_median_views_per_1000_inr']}/₹1k) | mean views={ours_eval['realized_views_mean_basis']:,} ({ours_eval['realized_mean_views_per_1000_inr']}/₹1k)")
    print(f"  Most-Followed  : {base_eval['creators']} creators, {base_eval['posts']} posts, spent ₹{base_eval['spent_inr']:,} | median views={base_eval['realized_views_median_basis']:,} ({base_eval['realized_median_views_per_1000_inr']}/₹1k) | mean views={base_eval['realized_views_mean_basis']:,} ({base_eval['realized_mean_views_per_1000_inr']}/₹1k)")
    print(f"  Lift vs Most-Followed: median {lift_med:+.1f}% | mean {lift_mean:+.1f}%")
    print(f"\nSaved full JSON report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
