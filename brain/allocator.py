"""Splits the budget across creators. Pure Python: no language model touches these numbers.

Prices are SIMULATED (we have no real rate cards): price per post = ₹0.10 per subscriber,
minimum ₹5,000, rounded to the nearest ₹1,000.
"""
import math

import pandas as pd

PRICE_PER_SUBSCRIBER = 0.10
MIN_PRICE = 5_000
MAX_POSTS = 3
REPEAT_DECAY = 0.8
CAP_SHARE = 0.30
CAUTIOUS_CAP_SHARE = 0.10
TIER_MISMATCH = 0.6
MIN_FIT = 0.10

PRICE_LABEL = "SIMULATED price: ₹0.10 per subscriber per post, minimum ₹5,000"


def price_for(subscribers: float) -> int:
    """Simulated price: ₹0.10/subscriber, rounded half-UP to the nearest ₹1,000, minimum ₹5,000."""
    if subscribers is None or subscribers != subscribers or subscribers <= 0:
        return MIN_PRICE
    rounded = int(math.floor(subscribers * PRICE_PER_SUBSCRIBER / 1000.0 + 0.5)) * 1000
    return max(MIN_PRICE, rounded)


def _post_factor(posts: int) -> float:
    return sum(REPEAT_DECAY ** i for i in range(posts))


def score(cand: pd.DataFrame) -> pd.DataFrame:
    cand = cand.copy()
    cand["views_used"] = cand["views_p10"].where(cand["status"] == "cautious", cand["views_p50"])
    tier_mult = cand["tier_match"].map({True: 1.0, False: TIER_MISMATCH})
    cand["value_per_1000_inr"] = (cand["views_used"] * cand["trend_boost"] * (0.5 + cand["brand_fit"])
                                  * tier_mult / cand["price"] * 1000).round(1)
    low_fit = (cand["brand_fit"] < MIN_FIT) & (cand["status"] != "excluded")
    cand.loc[low_fit, "status"] = "excluded"
    cand.loc[low_fit, "status_reason"] = "very few recent posts on these topics"
    return cand


def allocate(cand: pd.DataFrame, budget: int, include: set[str] = frozenset(),
             exclude: set[str] = frozenset()) -> tuple[list[dict], pd.DataFrame]:
    cand = score(cand)
    for c in exclude:
        if c in cand.index:
            cand.at[c, "status"] = "excluded"
            cand.at[c, "status_reason"] = "removed by the manager"
    for c in sorted(include):
        if c in cand.index and cand.at[c, "status"] == "excluded" and c not in exclude:
            is_anomalous = "anomaly" in cand.columns and bool(cand.at[c, "anomaly"])
            if is_anomalous:
                cand.at[c, "status"] = "cautious"
                cand.at[c, "status_reason"] = "added by the manager (check flagged numbers before paying)"
                cand.at[c, "views_used"] = cand.at[c, "views_p10"]
                t_mult = 1.0 if bool(cand.at[c, "tier_match"]) else TIER_MISMATCH
                cand.at[c, "value_per_1000_inr"] = round(
                    float(cand.at[c, "views_p10"])
                    * float(cand.at[c, "trend_boost"])
                    * (0.5 + float(cand.at[c, "brand_fit"]))
                    * t_mult
                    / float(cand.at[c, "price"])
                    * 1000,
                    1,
                )
            else:
                cand.at[c, "status"] = "ok"
                cand.at[c, "status_reason"] = "added by the manager"

    eligible = cand[cand["status"] != "excluded"]
    posts = {c: 0 for c in eligible.index}
    remaining = budget

    for c in sorted(include):
        if c in posts and eligible.at[c, "price"] <= remaining:
            posts[c] = 1
            remaining -= eligible.at[c, "price"]

    while True:
        best, best_val = None, -1.0
        for c, r in eligible.iterrows():
            k = posts[c]
            if k >= MAX_POSTS or r["price"] > remaining:
                continue
            cap = CAUTIOUS_CAP_SHARE if r["status"] == "cautious" else CAP_SHARE
            if (k + 1) * r["price"] > cap * budget:
                continue
            v = r["value_per_1000_inr"] * REPEAT_DECAY ** k
            if v > best_val:
                best, best_val = c, v
        if best is None:
            break
        posts[best] += 1
        remaining -= eligible.at[best, "price"]

    cand["posts"] = pd.Series(posts, dtype="float64").reindex(cand.index).fillna(0).astype(int)
    cand["spend"] = cand["posts"] * cand["price"]
    cand["rank"] = cand["value_per_1000_inr"].where(cand["status"] != "excluded").rank(ascending=False, method="first")

    last_pick_val = cand.loc[cand["posts"] > 0, "value_per_1000_inr"].min() if (cand["posts"] > 0).any() else None
    why = []
    for c, r in cand.iterrows():
        if r["posts"] > 0:
            why.append("")
        elif r["status"] == "excluded":
            why.append(r["status_reason"])
        else:
            cap = CAUTIOUS_CAP_SHARE if r["status"] == "cautious" else CAP_SHARE
            if r["price"] > cap * budget:
                why.append(f"one post costs more than {int(cap * 100)}% of the budget")
            elif last_pick_val is not None and r["value_per_1000_inr"] < last_pick_val:
                why.append("lower expected views per rupee than every creator we picked")
            else:
                why.append("budget ran out before reaching this creator")
    cand["why_not"] = why

    lines = []
    for c, r in cand[cand["posts"] > 0].sort_values("spend", ascending=False).iterrows():
        f = _post_factor(r["posts"])
        lines.append({
            "creator_id": c,
            "tier": r["tier"],
            "subscribers": int(r["subscribers"]),
            "posts": int(r["posts"]),
            "price_per_post_inr_simulated": int(r["price"]),
            "spend_inr": int(r["spend"]),
            "expected_views_low": int(r["views_p10"] * f),
            "expected_views_likely": int(r["views_p50"] * f),
            "expected_views_high": int(r["views_p90"] * f),
            "topic": r["topic"],
            "topic_trend": r["topic_label"],
            "topic_lift": float(r["topic_lift"]),
            "topic_posts": int(r["topic_posts"]),
            "brand_fit": float(r["brand_fit"]),
            "status": r["status"],
            "status_reason": r["status_reason"],
            "activity_status": str(r["activity_status"]) if "activity_status" in r and pd.notna(r["activity_status"]) else "active",
            "days_since_last_post": round(float(r["days_since_last_post"]), 1) if "days_since_last_post" in r and pd.notna(r["days_since_last_post"]) else None,
            "posts_last_30d": int(r["posts_last_30d"]) if "posts_last_30d" in r and pd.notna(r["posts_last_30d"]) else 0,
            "lifetime_uploads": int(r["lifetime_uploads"]) if "lifetime_uploads" in r and pd.notna(r["lifetime_uploads"]) else None,
        })
    return lines, cand


def baseline_most_followed(cand: pd.DataFrame, budget: int) -> list[dict]:
    """Baseline for the proof check: back the biggest creators first, one post each, same prices."""
    remaining, picks = budget, []
    for c, r in cand.sort_values("subscribers", ascending=False).iterrows():
        if r["price"] <= remaining and r["price"] <= CAP_SHARE * budget:
            picks.append({"creator_id": c, "spend_inr": int(r["price"]),
                          "expected_views_likely": int(r["views_p50"])})
            remaining -= r["price"]
    return picks