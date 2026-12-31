"""Train Direct + Residual LightGBM quantile regression ensemble (p10, p50, p90) for Influencer Intel.

Saves two artifacts:
  1. models/influencer_intel_eval.pkl  — trained STRICTLY on oldest 68% of posts (85% of 80%),
                                         calibrated with CQR on the next 12% (15% of 80%),
                                         leaving the newest 20% completely untouched for proof checks.
  2. models/influencer_intel_lgbm.pkl  — refit on ALL posts up to `as_of()` for live planning
                                         (reusing the CQR `cal_delta` learned on `val_cal`).

Run: python -m models.train_influencer_intel
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from brain import data
from models.features import FEATURE_COLS, apply_defaults, build_training_frame, compute_defaults

MODEL_DIR = Path(__file__).resolve().parent
EVAL_PATH = MODEL_DIR / "influencer_intel_eval.pkl"
PROD_PATH = MODEL_DIR / "influencer_intel_lgbm.pkl"

QUANTILES = (0.10, 0.50, 0.90)
ENSEMBLE_WEIGHTS = (0.5, 0.5)
LGB_PARAMS = dict(
    objective="quantile",
    n_estimators=400,
    learning_rate=0.04,
    num_leaves=31,
    min_child_samples=25,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)


def _fit_bundle(X: pd.DataFrame, y: np.ndarray) -> dict[float, LGBMRegressor]:
    fitted: dict[float, LGBMRegressor] = {}
    for q in QUANTILES:
        model = LGBMRegressor(alpha=q, **LGB_PARAMS)
        model.fit(X, y)
        fitted[q] = model
    return fitted


def predict_quantiles(bundle: dict, X: pd.DataFrame, apply_cqr: bool = True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return monotonic (p10, p50, p90) in log1p(views) space."""
    if "models_direct" in bundle and "models_residual" in bundle:
        w_dir, w_res = bundle.get("ensemble_weights", ENSEMBLE_WEIGHTS)
        models_dir = bundle["models_direct"]
        models_res = bundle["models_residual"]
        base = np.asarray(X["fmt_rec20_med"].values, dtype=float)
        preds = {
            q: (
                w_dir * np.asarray(models_dir[q].predict(X), dtype=float)
                + w_res * (base + np.asarray(models_res[q].predict(X), dtype=float))
            )
            for q in QUANTILES
        }
        p10, p50, p90 = preds[0.10], preds[0.50], preds[0.90]
    else:
        models = bundle["models"]
        p10 = np.asarray(models[0.10].predict(X), dtype=float)
        p50 = np.asarray(models[0.50].predict(X), dtype=float)
        p90 = np.asarray(models[0.90].predict(X), dtype=float)

    if apply_cqr:
        delta = float(bundle.get("cal_delta", 0.0))
        p10 = p10 - delta
        p90 = p90 + delta

    # Enforce quantile monotonicity and non-negative views
    p10 = np.maximum(p10, 0.0)
    p50 = np.maximum(p50, p10)
    p90 = np.maximum(p90, p50)
    return p10, p50, p90


def main() -> None:
    print("Loading clean_videos.csv and building strictly causal features...")
    vids = data.videos()
    df = build_training_frame(vids)
    n_total = len(df)

    # Strict time split: oldest 80% train, newest 20% held-out test
    cutoff = df["published_at"].quantile(0.80)
    train_all = df[df["published_at"] < cutoff].copy()
    test_df = df[df["published_at"] >= cutoff].copy()

    # Inside train_all: oldest 85% fit, newest 15% conformal calibration (ZERO peeking at test)
    val_cutoff = train_all["published_at"].quantile(0.85)
    train_fit = train_all[train_all["published_at"] < val_cutoff].copy()
    val_cal = train_all[train_all["published_at"] >= val_cutoff].copy()

    print(f"Total videos: {n_total:,} | Channels: {df['creator_id'].nunique()}")
    print(f"  train_fit : {len(train_fit):,} (< {val_cutoff.date()})")
    print(f"  val_cal   : {len(val_cal):,} ({val_cutoff.date()} to {cutoff.date()})")
    print(f"  test      : {len(test_df):,} (>= {cutoff.date()})")
    print(f"Features ({len(FEATURE_COLS)}): strictly pre-publish (subscribers & lifetime_uploads EXCLUDED)")

    eval_defaults = compute_defaults(train_fit)
    X_fit = apply_defaults(train_fit, eval_defaults)
    y_fit = train_fit["log_views"].values
    base_fit = X_fit["fmt_rec20_med"].values

    print("\nTraining evaluation Direct + Residual LightGBM quantile ensemble (alpha=0.10, 0.50, 0.90)...")
    eval_direct = _fit_bundle(X_fit, y_fit)
    eval_residual = _fit_bundle(X_fit, y_fit - base_fit)

    eval_bundle = {
        "models_direct": eval_direct,
        "models_residual": eval_residual,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "cal_delta": 0.0,
        "global_defaults": eval_defaults,
        "feature_cols": FEATURE_COLS,
        "cutoff": cutoff,
        "val_cutoff": val_cutoff,
        "train_fit_n": len(train_fit),
        "val_cal_n": len(val_cal),
        "test_n": len(test_df),
        "total_n": n_total,
        "as_of": df["published_at"].max(),
    }

    # Split-Conformal Quantile Regression (CQR) calibration on val_cal using raw ensemble predictions
    X_val = apply_defaults(val_cal, eval_defaults)
    y_val = val_cal["log_views"].values
    p10_v, _, p90_v = predict_quantiles(eval_bundle, X_val, apply_cqr=False)
    scores = np.maximum(p10_v - y_val, y_val - p90_v)
    n_val = len(scores)
    q_level = min((0.80 * (n_val + 1)) / n_val, 1.0)
    cal_delta = float(np.quantile(scores, q_level))
    raw_val_cov = float(((y_val >= p10_v) & (y_val <= p90_v)).mean())
    cal_val_cov = float(((y_val >= p10_v - cal_delta) & (y_val <= p90_v + cal_delta)).mean())
    print(f"  CQR calibration on val_cal: raw={raw_val_cov:.1%}, cal_delta={cal_delta:+.4f}, cal={cal_val_cov:.1%}")

    eval_bundle["cal_delta"] = cal_delta
    joblib.dump(eval_bundle, EVAL_PATH)
    print(f"Saved evaluation bundle -> {EVAL_PATH}")

    # Refit production ensemble on ALL videos up to as_of() for live planning
    print("\nRefitting production Direct + Residual LightGBM quantile ensemble on full dataset...")
    prod_defaults = compute_defaults(df)
    X_full = apply_defaults(df, prod_defaults)
    y_full = df["log_views"].values
    base_full = X_full["fmt_rec20_med"].values
    prod_direct = _fit_bundle(X_full, y_full)
    prod_residual = _fit_bundle(X_full, y_full - base_full)

    prod_bundle = {
        "models_direct": prod_direct,
        "models_residual": prod_residual,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "cal_delta": cal_delta,
        "global_defaults": prod_defaults,
        "feature_cols": FEATURE_COLS,
        "cutoff": cutoff,
        "train_fit_n": n_total,
        "as_of": df["published_at"].max(),
    }
    joblib.dump(prod_bundle, PROD_PATH)
    print(f"Saved production bundle -> {PROD_PATH}")

    # Top 10 features by split importance on both p50 models
    for label, mdl in (("direct", prod_direct[0.50]), ("residual", prod_residual[0.50])):
        imp = pd.Series(mdl.feature_importances_, index=FEATURE_COLS).sort_values(ascending=False)
        print(f"\nTop 10 features ({label} p50 split importance):")
        for k, v in imp.head(10).items():
            print(f"  {k:30s}: {int(v)}")


if __name__ == "__main__":
    main()
