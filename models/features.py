"""Strictly causal, pre-publish feature engineering for Influencer Intel (LightGBM).

ZERO LEAKAGE GUARANTEES:
- Every historical creator feature uses ONLY posts published strictly BEFORE the current post (`shift(1)`).
- `subscribers` is EXCLUDED because it was recorded on the fetch date (2026-12-27), not when each post went live.
- `fetched_at` and video age (`days_since_publish`) are EXCLUDED from features.
"""
import re
import numpy as np
import pandas as pd

from brain import data

# Keep aligned with agents/campaign_auditor.py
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
TAG_COLS = [f"cat_{t}" for t in TAG_SEEDS]

FEATURE_COLS: list[str] = [
    "creator_prior_n",
    "prior_med_log_views",
    "prior_mean_log_views",
    "prior_std_log_views",
    "prior_p10_log_views",
    "prior_p90_log_views",
    "prior_recent5_med_log_views",
    "prior_recent10_med_log_views",
    "prior_recent30_med_log_views",
    "momentum",
    "prior_format_med_log_views",
    "prior_format_n",
    "prior_med_er",
    "days_since_prev_post",
    "is_short",
    "log_seconds",
    "title_len",
    "title_word_count",
    "has_number",
    "has_exclaim_or_q",
    "has_non_ascii",
    "publish_dow",
    "publish_hour",
    "publish_month",
] + TAG_COLS + [
    "fmt_rec20_med",
    "fmt_rec20_std",
    "creator_iqr",
    "recent_form_5",
    "recent_form_10",
    "fmt_recent_form_5",
]


def _title_features(titles: pd.Series) -> pd.DataFrame:
    raw = titles.fillna("").astype(str)
    low = raw.str.lower()
    out = pd.DataFrame(index=titles.index)
    out["title_len"] = raw.str.len().astype(float)
    out["title_word_count"] = raw.str.split().str.len().astype(float)
    out["has_number"] = raw.str.contains(r"\d", regex=True).astype(float)
    out["has_exclaim_or_q"] = raw.str.contains(r"[!?]", regex=True).astype(float)
    out["has_non_ascii"] = raw.apply(lambda s: 1.0 if any(ord(ch) > 127 for ch in s) else 0.0)
    for tag, seeds in TAG_SEEDS.items():
        # boundary=False: legacy substring semantics, identical to what the shipped .pkl models were trained on.
        out[f"cat_{tag}"] = data.keyword_mask(low, seeds, boundary=False).astype(float)
    return out


def build_training_frame(vids: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build causal feature matrix + target (`log_views`) for every video row."""
    if vids is None:
        vids = data.videos()
    df = vids.sort_values(["published_at", "video_id"]).reset_index(drop=True).copy()
    df["log_views"] = np.log1p(df["views"].clip(lower=0).astype(float))
    df["is_short_int"] = df["is_short"].astype(int)
    df["is_short"] = df["is_short_int"].astype(float)
    df["log_seconds"] = np.log1p(df["seconds"].clip(lower=0).astype(float))

    # Pre-publish engagement rate (computed per post, then shifted so only past posts are seen)
    likes_ok = df["likes"].notna()
    comments = df["comments"].fillna(0.0)
    views_safe = df["views"].clip(lower=1).astype(float)
    df["_er"] = np.where(likes_ok, (df["likes"] + comments) / views_safe, np.nan)

    g = df.groupby("creator_id", sort=False)
    df["creator_prior_n"] = g.cumcount().astype(float)

    df["prior_med_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    df["prior_mean_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean())
    df["prior_std_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=2).std())
    df["prior_p10_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).quantile(0.10))
    df["prior_p90_log_views"] = g["log_views"].transform(lambda s: s.shift(1).expanding(min_periods=1).quantile(0.90))

    df["prior_recent5_med_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).median())
    df["prior_recent10_med_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).median())
    df["prior_recent30_med_log_views"] = g["log_views"].transform(lambda s: s.shift(1).rolling(30, min_periods=1).median())
    df["momentum"] = df["prior_recent5_med_log_views"] - df["prior_med_log_views"]

    gf = df.groupby(["creator_id", "is_short_int"], sort=False)
    df["prior_format_n"] = gf.cumcount().astype(float)
    df["prior_format_med_log_views"] = gf["log_views"].transform(
        lambda s: s.shift(1).expanding(min_periods=1).median()
    ).fillna(df["prior_med_log_views"])

    # Strictly causal format-specific baseline, spread, and recent-form residual features
    df["fmt_rec20_med"] = gf["log_views"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).median()
    ).fillna(df["prior_recent30_med_log_views"])
    df["fmt_rec20_std"] = gf["log_views"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=2).std()
    ).fillna(df["prior_std_log_views"])
    df["creator_iqr"] = df["prior_p90_log_views"] - df["prior_p10_log_views"]
    df["_res"] = df["log_views"] - df["fmt_rec20_med"]
    df["recent_form_5"] = g["_res"].transform(lambda s: s.shift(1).rolling(5, min_periods=1).mean())
    df["recent_form_10"] = g["_res"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
    df["fmt_recent_form_5"] = gf["_res"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    ).fillna(df["recent_form_5"])

    df["prior_med_er"] = g["_er"].transform(lambda s: s.shift(1).expanding(min_periods=1).median())
    prev_dt = g["published_at"].shift(1)
    df["days_since_prev_post"] = ((df["published_at"] - prev_dt).dt.total_seconds() / 86400.0).clip(lower=0.0, upper=365.0)

    pub_utc = df["published_at"].dt.tz_convert("UTC")
    df["publish_dow"] = pub_utc.dt.dayofweek.astype(float)
    df["publish_hour"] = pub_utc.dt.hour.astype(float)
    df["publish_month"] = pub_utc.dt.month.astype(float)

    t_feats = _title_features(df["title"])
    for col in t_feats.columns:
        df[col] = t_feats[col].values

    return df.drop(columns=["_er", "_res", "is_short_int"])


def compute_defaults(train_df: pd.DataFrame) -> dict[str, float]:
    """Compute column medians strictly on train_fit so zero leakage enters val or test."""
    defaults: dict[str, float] = {}
    for col in FEATURE_COLS:
        val = train_df[col].median()
        defaults[col] = float(val) if pd.notna(val) else 0.0
    defaults["_global_log_views_med"] = float(train_df["log_views"].median())
    return defaults


def apply_defaults(df: pd.DataFrame, defaults: dict[str, float]) -> pd.DataFrame:
    X = df[FEATURE_COLS].copy()
    for col in FEATURE_COLS:
        X[col] = X[col].fillna(defaults.get(col, 0.0)).astype(float)
    return X


def build_next_post_features(
    vids: pd.DataFrame,
    keywords: list[str] | None = None,
    cutoff: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build one causal inference row per creator representing their next post as of `cutoff`."""
    hist = vids.sort_values(["published_at", "video_id"]).copy()
    if cutoff is not None:
        hist = hist[hist["published_at"] < cutoff].copy()
    if hist.empty:
        return pd.DataFrame(columns=FEATURE_COLS)

    as_of = cutoff if cutoff is not None else hist["published_at"].max()
    as_of_utc = as_of.tz_convert("UTC") if as_of.tzinfo is not None else as_of.tz_localize("UTC")

    hist["log_views"] = np.log1p(hist["views"].clip(lower=0).astype(float))
    hist["is_short_int"] = hist["is_short"].astype(int)
    hist["seconds_f"] = hist["seconds"].clip(lower=0).astype(float)
    likes_ok = hist["likes"].notna()
    comments = hist["comments"].fillna(0.0)
    views_safe = hist["views"].clip(lower=1).astype(float)
    hist["er"] = np.where(likes_ok, (hist["likes"] + comments) / views_safe, np.nan)

    # Causal per-post baseline & residual on history strictly < cutoff (train/serve parity)
    g_h = hist.groupby("creator_id", sort=False)
    gf_h = hist.groupby(["creator_id", "is_short_int"], sort=False)
    hist["_rec30"] = g_h["log_views"].transform(lambda s: s.shift(1).rolling(30, min_periods=1).median())
    hist["_fmt_base"] = gf_h["log_views"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=1).median()
    ).fillna(hist["_rec30"])
    hist["_res"] = hist["log_views"] - hist["_fmt_base"]

    # Active category flags based on goal keywords
    kw_blob = " ".join(k.lower().strip() for k in (keywords or []) if k and k.strip())
    active_tags = {
        tag: (1.0 if kw_blob and any(seed in kw_blob or k in seed for seed in seeds for k in (keywords or []) if len(k.strip()) >= 3) else 0.0)
        for tag, seeds in TAG_SEEDS.items()
    }

    rows = []
    for cid, grp in hist.groupby("creator_id", sort=True):
        lv = grp["log_views"].values
        n = len(lv)
        rec30 = lv[-30:]
        rec10 = lv[-10:]
        rec5 = lv[-5:]
        med_all = float(np.median(lv))
        med_rec5 = float(np.median(rec5))

        dom_short = int(grp["is_short_int"].tail(30).mean() >= 0.5)
        fmt_lv = grp.loc[grp["is_short_int"] == dom_short, "log_views"].values
        fmt_n = len(fmt_lv)
        fmt_med = float(np.median(fmt_lv)) if fmt_n > 0 else med_all

        fmt_rec20_lv = fmt_lv[-20:]
        fmt_rec20_med = float(np.median(fmt_rec20_lv)) if len(fmt_rec20_lv) > 0 else float(np.median(rec30))
        fmt_rec20_std = (
            float(np.std(fmt_rec20_lv, ddof=1))
            if len(fmt_rec20_lv) >= 2
            else (float(np.std(lv, ddof=1)) if n >= 2 else np.nan)
        )
        creator_iqr = float(np.quantile(lv, 0.90) - np.quantile(lv, 0.10))
        res_all = grp["_res"].dropna().values
        recent_form_5 = float(np.mean(res_all[-5:])) if len(res_all) > 0 else np.nan
        recent_form_10 = float(np.mean(res_all[-10:])) if len(res_all) > 0 else np.nan
        fmt_res = grp.loc[grp["is_short_int"] == dom_short, "_res"].dropna().values
        fmt_recent_form_5 = float(np.mean(fmt_res[-5:])) if len(fmt_res) > 0 else recent_form_5

        rec_sec = float(grp["seconds_f"].tail(30).median())
        er_vals = grp["er"].dropna().values
        med_er = float(np.median(er_vals)) if len(er_vals) > 0 else np.nan

        if n >= 2:
            gaps = grp["published_at"].diff().dt.total_seconds().dropna().values / 86400.0
            days_gap = float(np.clip(np.median(gaps[-10:]), 0.0, 365.0))
        else:
            days_gap = np.nan

        recent_titles = grp["title"].tail(30).fillna("").astype(str)
        rec_dow = float(grp["published_at"].tail(30).dt.tz_convert("UTC").dt.dayofweek.median())
        rec_hour = float(grp["published_at"].tail(30).dt.tz_convert("UTC").dt.hour.median())

        row = {
            "creator_id": cid,
            "creator_prior_n": float(n),
            "prior_med_log_views": med_all,
            "prior_mean_log_views": float(np.mean(lv)),
            "prior_std_log_views": float(np.std(lv, ddof=1)) if n >= 2 else np.nan,
            "prior_p10_log_views": float(np.quantile(lv, 0.10)),
            "prior_p90_log_views": float(np.quantile(lv, 0.90)),
            "prior_recent5_med_log_views": med_rec5,
            "prior_recent10_med_log_views": float(np.median(rec10)),
            "prior_recent30_med_log_views": float(np.median(rec30)),
            "momentum": med_rec5 - med_all,
            "prior_format_med_log_views": fmt_med,
            "prior_format_n": float(fmt_n),
            "prior_med_er": med_er,
            "days_since_prev_post": days_gap,
            "is_short": float(dom_short),
            "log_seconds": float(np.log1p(rec_sec)),
            "title_len": float(recent_titles.str.len().median()),
            "title_word_count": float(recent_titles.str.split().str.len().median()),
            "has_number": float(recent_titles.str.contains(r"\d", regex=True).mean()),
            "has_exclaim_or_q": float(recent_titles.str.contains(r"[!?]", regex=True).mean()),
            "has_non_ascii": float(recent_titles.apply(lambda s: 1.0 if any(ord(ch) > 127 for ch in s) else 0.0).mean()),
            "publish_dow": rec_dow,
            "publish_hour": rec_hour,
            "publish_month": float(as_of_utc.month),
            "fmt_rec20_med": fmt_rec20_med,
            "fmt_rec20_std": fmt_rec20_std,
            "creator_iqr": creator_iqr,
            "recent_form_5": recent_form_5,
            "recent_form_10": recent_form_10,
            "fmt_recent_form_5": fmt_recent_form_5,
        }
        for tag, val in active_tags.items():
            row[f"cat_{tag}"] = val
        rows.append(row)

    out = pd.DataFrame(rows).set_index("creator_id")
    return out
