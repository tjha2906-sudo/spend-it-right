"""Campaign Auditor (Person 2) — scikit-learn Isolation Forest + Content Classifier.

Two components:
1. Odd-pattern detection (`sklearn.ensemble.IsolationForest`):
   Runs on 6 creator-level numeric signals from the creator's recent posts.
   Flagged creators get plain-English `reasons` explaining which metrics stood out.
   IMPORTANT: Flags mean "something to check before paying", never an accusation.

2. Content tagging (`TfidfVectorizer` + `OneVsRestClassifier(LogisticRegression)`):
   Weakly trained once on video titles across 8 beauty categories, then predicts
   each creator's top content tags and contributes to `brand_fit` (0..1).
"""
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler

from brain import data

SOURCE = "campaign_auditor (sklearn IsolationForest + TF-IDF LogisticRegression + activity check)"

TAG_SEEDS: dict[str, list[str]] = {
    "skincare": ["skin", "skincare", "serum", "moisturi", "sunscreen", "spf", "face wash", "acne", "glow", "toner", "pimple", "tan"],
    "makeup": ["makeup", "make up", "lipstick", "foundation", "kajal", "eyeliner", "blush", "concealer", "mascara", "compact", "lip"],
    "hair": ["hair", "shampoo", "hairstyle", "conditioner", "hairfall", "dandruff", "scalp"],
    "bridal": ["bridal", "bride", "wedding", "dulhan", "shaadi", "mehendi"],
    "grwm": ["grwm", "get ready", "ready with me"],
    "review": ["review", "first impression", "honest", "worth it", "tested"],
    "tutorial": ["tutorial", "how to", "step by step", "routine", "guide", "tips"],
    "haul": ["haul", "unboxing", "favourites", "favorites", "empties", "affordable", "under "],
}
TAG_NAMES = list(TAG_SEEDS.keys())

CONTAMINATION = 0.12
TAG_PROB_THRESHOLD = 0.35


@lru_cache(maxsize=1)
def _fit_content_classifier() -> tuple[TfidfVectorizer, OneVsRestClassifier]:
    """Train a lightweight multi-label TF-IDF + LogisticRegression classifier on video titles."""
    vids = data.videos()
    titles = vids["title_l"].fillna("")
    y = np.column_stack([data.keyword_mask(titles, kws).astype(int).values for kws in TAG_SEEDS.values()])

    # Keep only videos that have at least one weak label so the classifier learns clean signal
    labeled = y.sum(axis=1) > 0
    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=2000, min_df=3, sublinear_tf=True)
    X = vec.fit_transform(titles[labeled])
    clf = OneVsRestClassifier(LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
    clf.fit(X, y[labeled])
    return vec, clf


def _robust_z(s: pd.Series) -> pd.Series:
    med = float(s.median())
    mad = float((s - med).abs().median())
    if mad <= 1e-9:
        return pd.Series(0.0, index=s.index)
    return (s - med) / (1.4826 * mad)


def _explain_anomaly(row: pd.Series, z_row: pd.Series) -> list[str]:
    notes: list[tuple[float, str]] = []
    if row["likes_hidden_share"] > 0.5:
        notes.append((2.0, f"likes are hidden on {row['likes_hidden_share']:.0%} of recent posts, so engagement cannot be fully checked"))
    if row["likes_hidden_share"] < 0.8:
        if z_row["log_er"] < -1.8:
            notes.append((abs(z_row["log_er"]), f"engagement rate ({row['engagement_rate']:.4f}) is noticeably below similar creators"))
        if z_row["log_er"] > 2.2:
            notes.append((abs(z_row["log_er"]), f"engagement rate ({row['engagement_rate']:.4f}) is unusually high vs peers"))
        if z_row["log_cl"] > 2.2 or z_row["log_cl"] < -2.2:
            notes.append((abs(z_row["log_cl"]), "comment-to-like ratio differs sharply from other beauty creators"))
    if z_row["log_vps"] > 1.8:
        notes.append((abs(z_row["log_vps"]), f"typical views are {row['views_per_sub']:.2f}x subscribers, unusually high"))
    if z_row["log_spike"] > 1.8 or row["spike"] > 30:
        notes.append((max(abs(z_row["log_spike"]), 2.5), f"one recent post got {row['spike']:.0f}x the creator's usual views"))
    if z_row["log_cv"] > 2.0:
        notes.append((abs(z_row["log_cv"]), "recent post views swing very widely compared with peers"))

    notes.sort(key=lambda x: -x[0])
    if notes:
        return [msg for _, msg in notes[:3]]
    return ["overall engagement and view pattern stands out from peer creators — worth a quick manual check"]


def audit_all(keywords: list[str], avoid: list[str]) -> pd.DataFrame:
    recent = data.recent_posts().copy()
    subs = data.creators()["subscribers"]

    # Compute engagement & comment-to-like only on posts where likes are visible
    visible_likes = recent["likes"].notna()
    comments = recent["comments"].fillna(0.0)
    views = recent["views"].clip(lower=1).astype(float)
    recent["er"] = np.where(visible_likes, (recent["likes"] + comments) / views, np.nan)
    recent["cl"] = np.where(visible_likes, comments / (recent["likes"] + 1.0), np.nan)
    g = recent.groupby("creator_id")

    df = pd.DataFrame({
        "engagement_rate": g["er"].median(),
        "median_views": g["views"].median(),
        "mean_views": g["views"].mean(),
        "std_views": g["views"].std().fillna(0.0),
        "max_views": g["views"].max(),
        "likes_hidden_share": g["likes"].apply(lambda s: float(s.isna().mean())),
        "comment_like_ratio": g["cl"].median(),
    })
    # Impute hidden-likes creators with peer medians so missing likes don't skew IsolationForest
    df["engagement_rate"] = df["engagement_rate"].fillna(df["engagement_rate"].median())
    df["comment_like_ratio"] = df["comment_like_ratio"].fillna(df["comment_like_ratio"].median())
    df["views_per_sub"] = df["median_views"] / subs.reindex(df.index).clip(lower=1)
    df["spike"] = df["max_views"] / df["median_views"].clip(lower=1)
    df["cv_views"] = df["std_views"] / df["mean_views"].clip(lower=1)

    feats = pd.DataFrame({
        "log_er": np.log1p(df["engagement_rate"].clip(lower=0) * 1000.0),
        "log_vps": np.log1p(df["views_per_sub"].clip(lower=0) * 100.0),
        "log_spike": np.log1p(df["spike"].clip(lower=0)),
        "log_cv": np.log1p(df["cv_views"].clip(lower=0)),
        "log_cl": np.log1p(df["comment_like_ratio"].clip(lower=0) * 100.0),
    }, index=df.index).replace([np.inf, -np.inf], 0.0).fillna(0.0)

    # 1. Isolation Forest anomaly detection
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(feats.values)
    iso = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=42,
    )
    preds = iso.fit_predict(X_scaled)
    raw_scores = iso.decision_function(X_scaled)  # lower = more anomalous

    z_feats = feats.apply(_robust_z)
    df["anomaly"] = preds == -1
    df["anomaly_score"] = np.round(-raw_scores, 4)  # higher = more unusual
    df["reasons"] = [
        _explain_anomaly(df.loc[c], z_feats.loc[c]) if df.at[c, "anomaly"] else []
        for c in df.index
    ]

    # 2. Content classifier (TF-IDF + LogisticRegression)
    vec, clf = _fit_content_classifier()
    X_recent = vec.transform(recent["title_l"].fillna(""))
    probs = clf.predict_proba(X_recent)
    prob_df = pd.DataFrame(probs, index=recent.index, columns=TAG_NAMES)
    prob_df["creator_id"] = recent["creator_id"].values
    creator_probs = prob_df.groupby("creator_id")[TAG_NAMES].mean().reindex(df.index).fillna(0.0)

    tag_lists: dict[str, list[str]] = {}
    for c in df.index:
        row_p = creator_probs.loc[c].sort_values(ascending=False)
        picked = [t for t, p in row_p.items() if p >= TAG_PROB_THRESHOLD][:3]
        if not picked:
            picked = [str(row_p.index[0])]
        tag_lists[c] = picked
    df["content_tags"] = pd.Series(tag_lists)

    # 3. Deterministic dormancy check (fetch-date activity — NOT fed to IsolationForest)
    act = data.creator_activity().reindex(df.index)
    df["lifetime_uploads"] = act["lifetime_uploads"].fillna(0).astype(int) if "lifetime_uploads" in act.columns else 0
    df["days_since_last_post"] = act["days_since_last_post"] if "days_since_last_post" in act.columns else np.nan
    df["posts_last_30d"] = act["posts_last_30d"].fillna(0).astype(int) if "posts_last_30d" in act.columns else 0
    df["activity_status"] = act["activity_status"].fillna("active") if "activity_status" in act.columns else "active"

    for c in df.index:
        if df.at[c, "activity_status"] == "dormant":
            days = df.at[c, "days_since_last_post"]
            days_txt = f"{int(round(float(days)))}" if pd.notna(days) else ">60"
            msg = f"no new posts for {days_txt} days as of {data.activity_as_of().date()} (dormant) — confirm creator is still active before paying"
            df.at[c, "anomaly"] = True
            cur_reasons = list(df.at[c, "reasons"])
            cur_reasons.append(msg)
            df.at[c, "reasons"] = cur_reasons

    # Brand fit combines direct topic keyword share + classifier alignment - avoid penalty
    on_topic = data.keyword_mask(recent["title_l"], keywords)
    avoid_hit = data.keyword_mask(recent["title_l"], avoid)
    recent_m = recent.assign(on_topic=on_topic, avoid_hit=avoid_hit)
    gm = recent_m.groupby("creator_id")
    df["topic_share"] = gm["on_topic"].mean().reindex(df.index).fillna(0.0)
    df["avoid_hits"] = gm["avoid_hit"].sum().reindex(df.index).fillna(0).astype(int)

    # Classifier alignment: which tag buckets overlap with the goal keywords
    kw_blob = " ".join(k.lower() for k in keywords)
    goal_tags = [t for t, seed in TAG_SEEDS.items() if any(s in kw_blob or kw_blob_w in s for s in seed for kw_blob_w in keywords if len(kw_blob_w) >= 3)]
    clf_fit = creator_probs[goal_tags].max(axis=1) if goal_tags else pd.Series(0.0, index=df.index)

    avoid_penalty = (df["avoid_hits"] / gm.size().reindex(df.index).clip(lower=1)) * 3.0
    df["brand_fit"] = (df["topic_share"] * 1.6 + clf_fit * 0.4 - avoid_penalty).clip(0.0, 1.0).round(2)
    df["source"] = SOURCE
    return df[[
        "anomaly", "reasons", "content_tags", "brand_fit", "avoid_hits",
        "topic_share", "anomaly_score", "activity_status",
        "days_since_last_post", "posts_last_30d", "lifetime_uploads", "source",
    ]]
