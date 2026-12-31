"""Influencer Intel (Person 1) — Trained LightGBM Quantile Regression (p10, p50, p90).

Predicts each creator's next-post view range [p10, p50, p90] using strictly causal
pre-publish features (no subscriber leakage), calibrated with Conformalized Quantile
Regression (CQR), and adjusted mildly by each creator's historical on-topic lift.
"""
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from brain import data
from models.features import apply_defaults, build_next_post_features
from models.train_influencer_intel import PROD_PATH, predict_quantiles

MIN_TOPIC_POSTS = 3
SOURCE = "influencer_intel (Direct+Residual LightGBM quantile ensemble p10/p50/p90 + CQR)"


@lru_cache(maxsize=1)
def _load_bundle() -> dict:
    if not PROD_PATH.exists():
        raise FileNotFoundError(
            f"Missing trained model at {PROD_PATH}. Run `python -m models.train_influencer_intel` first."
        )
    return joblib.load(PROD_PATH)


def predict_all(keywords: list[str]) -> pd.DataFrame:
    vids = data.videos()
    recent = data.recent_posts()
    bundle = _load_bundle()

    # Build causal next-post feature row per creator (all history up to as_of())
    feat_df = build_next_post_features(vids, keywords=keywords, cutoff=None)
    X = apply_defaults(feat_df, bundle["global_defaults"])
    p10_log, p50_log, p90_log = predict_quantiles(bundle, X, apply_cqr=True)

    q = pd.DataFrame(
        {
            "views_p10": np.expm1(p10_log),
            "views_p50": np.expm1(p50_log),
            "views_p90": np.expm1(p90_log),
        },
        index=feat_df.index,
    )
    q["recent_posts"] = recent.groupby("creator_id").size().reindex(q.index).fillna(0).astype(int)

    # On-topic vs usual lift (only applied when creator has >= MIN_TOPIC_POSTS on-topic posts)
    vids_t = vids.assign(on_topic=data.keyword_mask(vids["title_l"], keywords))
    usual = vids_t.groupby("creator_id")["views"].median()
    topic_med = vids_t[vids_t["on_topic"]].groupby("creator_id")["views"].median()
    topic_n = vids_t[vids_t["on_topic"]].groupby("creator_id").size()

    q["topic_posts"] = topic_n.reindex(q.index).fillna(0).astype(int)
    lift = (topic_med / usual).reindex(q.index)
    lift = lift.where(q["topic_posts"] >= MIN_TOPIC_POSTS, 1.0).fillna(1.0)
    # Mild dampened lift so LightGBM remains the primary prediction driver
    q["topic_lift"] = lift.clip(0.5, 2.0).round(2)
    dampened = 1.0 + 0.5 * (q["topic_lift"] - 1.0)

    for c in ["views_p10", "views_p50", "views_p90"]:
        q[c] = (q[c] * dampened).round(0)

    # Guarantee monotonic range after rounding
    q["views_p50"] = np.maximum(q["views_p50"], q["views_p10"])
    q["views_p90"] = np.maximum(q["views_p90"], q["views_p50"])
    q["source"] = SOURCE
    return q
