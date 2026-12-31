"""Loads clean_videos.csv once, hides creator names behind codes (C001...), and matches titles to keywords."""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "clean_videos.csv"
ACTIVITY_FILE = ROOT / "creator_activity.csv"
DEC_TITLES_FILE = ROOT / "recent_dec_titles.csv"
RECENT_N = 30


@lru_cache(maxsize=1)
def videos() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
    codes = {cid: f"C{i + 1:03d}" for i, cid in enumerate(sorted(df["channel_id"].unique()))}
    df["creator_id"] = df["channel_id"].map(codes)
    df["title_l"] = df["title"].str.lower()
    df["likes"] = pd.to_numeric(df["likes"], errors="coerce")
    df["comments"] = pd.to_numeric(df["comments"], errors="coerce")
    return df.sort_values("published_at").reset_index(drop=True)


def as_of() -> pd.Timestamp:
    """The 'today' the prototype plans from: date of the newest post in our data."""
    return videos()["published_at"].max()


@lru_cache(maxsize=1)
def creator_activity() -> pd.DataFrame:
    if ACTIVITY_FILE.exists():
        try:
            act = pd.read_csv(ACTIVITY_FILE)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(
                columns=["lifetime_uploads", "last_post_at", "days_since_last_post", "posts_last_30d", "posts_last_7d", "activity_status"],
                index=pd.Index([], name="creator_id"),
            )
        act["last_post_at"] = pd.to_datetime(act["last_post_at"], utc=True)
        return act.set_index("creator_id")
    df = videos()
    end = df["published_at"].max()
    last_post = df.groupby("creator_id")["published_at"].max()
    days = ((end - last_post).dt.total_seconds() / 86400.0).round(1)
    cut_30 = end - pd.Timedelta(days=30)
    cut_7 = end - pd.Timedelta(days=7)
    p30 = df[df["published_at"] > cut_30].groupby("creator_id").size()
    p7 = df[df["published_at"] > cut_7].groupby("creator_id").size()
    status = days.apply(lambda d: "active" if d <= 30 else ("slowing" if d <= 60 else "dormant"))
    return pd.DataFrame({
        "lifetime_uploads": df.groupby("creator_id").size(),
        "last_post_at": last_post,
        "days_since_last_post": days,
        "posts_last_30d": p30.reindex(last_post.index).fillna(0).astype(int),
        "posts_last_7d": p7.reindex(last_post.index).fillna(0).astype(int),
        "activity_status": status,
    })


@lru_cache(maxsize=1)
def recent_dec_titles() -> pd.DataFrame:
    if DEC_TITLES_FILE.exists():
        try:
            df = pd.read_csv(DEC_TITLES_FILE)
        except pd.errors.EmptyDataError:
            return pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"])
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        df["title_l"] = df["title"].fillna("").str.lower()
        return df.sort_values("published_at").reset_index(drop=True)
    return pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"])


def activity_as_of() -> pd.Timestamp:
    act = creator_activity()
    if not act.empty and act["last_post_at"].notna().any():
        return act["last_post_at"].max()
    return as_of()


@lru_cache(maxsize=1)
def creators() -> pd.DataFrame:
    df = videos()
    g = df.groupby("creator_id")
    out = pd.DataFrame({
        "subscribers": g["subscribers"].last(),   # NOTE: recorded on fetch date, not at post time
        "total_posts": g.size(),
        "shorts_share": g["is_short"].mean(),
        "last_post": g["published_at"].max(),
    })
    act = creator_activity()
    cols = ["lifetime_uploads", "last_post_at", "days_since_last_post", "posts_last_30d", "posts_last_7d", "activity_status"]
    out = out.join(act[[c for c in cols if c in act.columns]])
    return out


def recent_posts(n: int = RECENT_N) -> pd.DataFrame:
    return videos().groupby("creator_id", group_keys=False).tail(n)


def keyword_mask(titles: pd.Series, keywords: list[str], boundary: bool = True) -> pd.Series:
    """True where a title contains any keyword (regex-escaped, case-insensitive, NaN-safe).

    boundary=True (default): a keyword must START at a word boundary, so 'tan' matches 'tan removal' and
    'tanning' but not 'instant', while stems such as 'moisturi' still match 'moisturizer'.
    boundary=False keeps the legacy raw-substring behaviour. models/features.py pins it, because the
    trained LightGBM artifacts were fit on features built that way.
    """
    words = [re.escape(k.lower().strip()) for k in keywords if k and k.strip()]
    if not words:
        return pd.Series(False, index=titles.index)
    pattern = "|".join(words)
    if boundary:
        pattern = r"(?<!\w)(?:" + pattern + ")"
    return titles.str.contains(pattern, regex=True, case=False, na=False)


def tier(subscribers: float) -> str:
    if subscribers is None or subscribers != subscribers:  # NaN / missing size: assume smallest tier, never 'macro'
        return "micro"
    if subscribers < 100_000:
        return "micro"
    if subscribers < 1_000_000:
        return "mid"
    return "macro"