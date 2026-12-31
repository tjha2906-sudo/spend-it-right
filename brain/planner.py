"""Orchestrator: goal -> three agents -> resolver -> allocator -> plan. Also keeps session state."""
import uuid
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from agents import campaign_auditor, influencer_intel, trend_scout
from brain import allocator, data, resolver
from brain.contracts import GoalSpec


def _all_keywords(goal: GoalSpec) -> list[str]:
    return sorted({k for t in goal.topics for k in t.keywords})


def build_candidates(goal: GoalSpec) -> tuple[pd.DataFrame, list[dict], list[dict]]:
    kws = _all_keywords(goal)
    intel = influencer_intel.predict_all(kws)
    audit = campaign_auditor.audit_all(kws, goal.avoid)
    trends = trend_scout.score_topics(goal.topics)
    info = data.creators()

    cand = intel.join(audit[[
        "anomaly", "reasons", "content_tags", "brand_fit", "avoid_hits",
        "topic_share", "activity_status", "days_since_last_post",
        "posts_last_30d", "lifetime_uploads",
    ]])
    cand = cand.join(info[["subscribers"]])
    cand["tier"] = cand["subscribers"].apply(data.tier)
    cand["tier_match"] = (goal.creator_type == "any") | (cand["tier"] == goal.creator_type)
    cand["price"] = cand["subscribers"].apply(allocator.price_for)

    # which goal topic each creator covers most, and how that topic is trending
    recent = data.recent_posts()
    shares = pd.DataFrame({
        t.name: recent.assign(m=data.keyword_mask(recent["title_l"], t.keywords)).groupby("creator_id")["m"].mean()
        for t in goal.topics
    })
    best_topic = shares.idxmax(axis=1).where(shares.max(axis=1) >= 0.05)
    trend_by_name = {t.topic: t for t in trends}
    cand["topic"] = best_topic.reindex(cand.index).fillna("none")
    cand["topic_label"] = cand["topic"].map(lambda n: trend_by_name[n].label if n in trend_by_name else "unknown")
    cand["topic_growth"] = cand["topic"].map(lambda n: trend_by_name[n].growth if n in trend_by_name else None)
    g = pd.to_numeric(cand["topic_growth"], errors="coerce").fillna(0).clip(-0.5, 1.0)
    cand["trend_boost"] = (1 + 0.5 * g).round(2)

    cand["status"] = "ok"
    cand["status_reason"] = ""
    cand, conflicts = resolver.resolve(cand)
    return cand, conflicts, [t.model_dump() for t in trends]


@dataclass
class Session:
    goal_text: str
    goal: GoalSpec
    budget: int
    include: set = field(default_factory=set)
    exclude: set = field(default_factory=set)
    cand: pd.DataFrame | None = None
    conflicts: list = field(default_factory=list)
    trends: list = field(default_factory=list)
    plan: dict | None = None
    approved: bool = False
    history: list = field(default_factory=list)
    cand_scored: pd.DataFrame | None = None


SESSIONS: dict[str, Session] = {}
MAX_SESSIONS = 500  # oldest sessions are evicted so the in-memory store cannot grow without bound


def new_session(goal_text: str, goal: GoalSpec, budget: int) -> tuple[str, Session]:
    sid = uuid.uuid4().hex
    s = Session(goal_text=goal_text, goal=goal, budget=budget)
    refresh_agents(s)
    SESSIONS[sid] = s
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.pop(next(iter(SESSIONS)))
    return sid, s


def refresh_agents(s: Session):
    s.cand, s.conflicts, s.trends = build_candidates(s.goal)


def _data_label() -> str:
    """Provenance line derived from the loaded files (never hard-coded counts/dates)."""
    as_of = data.activity_as_of()
    return (f"Public YouTube Data API v3 statistics fetched {as_of.date()} "
            f"({len(data.videos()):,} stabilized videos >=30d old for view modeling + "
            f"{len(data.recent_dec_titles()):,} {as_of.strftime('%b %Y')} uploads for activity & posting trends); "
            "creator names hidden")


def make_plan(s: Session) -> dict:
    lines, table = allocator.allocate(s.cand, s.budget, s.include, s.exclude)
    s.cand_scored = table
    spent = sum(l["spend_inr"] for l in lines)
    tot = {k: sum(l[f"expected_views_{k}"] for l in lines) for k in ("low", "likely", "high")}
    chosen = {l["creator_id"] for l in lines}

    given_up = (table[(table["posts"] == 0) & (table["status"] != "excluded")]
                .sort_values("value_per_1000_inr", ascending=False).head(3))
    biggest_unpicked = table[table["posts"] == 0].sort_values("subscribers", ascending=False).head(1)

    risks = []
    for l in lines:
        if l["topic_posts"] < 6:
            risks.append(f"{l['creator_id']}: only {l['topic_posts']} past posts on this topic, so the on-topic estimate is less certain")
        if l["expected_views_high"] > 5 * max(l["expected_views_likely"], 1):
            risks.append(f"{l['creator_id']}: wide range ({l['expected_views_low']:,} to {l['expected_views_high']:,} views)")
        if l.get("activity_status") in ("slowing", "dormant"):
            days_val = l.get("days_since_last_post")
            days_txt = f"{int(round(float(days_val)))}" if days_val is not None else "30+"
            risks.append(f"{l['creator_id']}: hasn't posted in {days_txt} days ({l['activity_status']}) — confirm availability before booking")
    falling = [t["topic"] for t in s.trends if t["label"] == "falling"]
    if falling:
        risks.append("topics cooling down: " + ", ".join(falling))
    predictions_source = str(s.cand["source"].iloc[0]) if len(s.cand) else "n/a (no creators in pool)"
    if "standin" in predictions_source.lower():
        risks.append("predictions come from a stand-in (creator recent-average baseline) until the trained model is plugged in")

    # Prioritize conflicts in chosen/given_up, then highest-value hot_topic_vs_unverified_numbers
    primary_ids = chosen | set(given_up.index)
    primary = [c for c in s.conflicts if c["creator_id"] in primary_ids]
    seen_ids = {c["creator_id"] for c in primary}
    hot_rest = [
        c for c in s.conflicts
        if c["creator_id"] not in seen_ids and c["rule"] == "hot_topic_vs_unverified_numbers"
    ]
    hot_rest.sort(
        key=lambda c: float(table.loc[c["creator_id"], "views_p50"] / max(table.loc[c["creator_id"], "price"], 1)),
        reverse=True,
    )
    surfaced_conflicts = (primary + hot_rest)[:5]

    s.plan = {
        "as_of_date": str(data.activity_as_of().date()),
        "views_cutoff_date": str(data.as_of().date()),
        "goal": s.goal.model_dump(),
        "budget_inr": s.budget,
        "spent_inr": spent,
        "left_inr": s.budget - spent,
        "lines": lines,
        "totals": {
            "creators": len(lines),
            "posts": sum(l["posts"] for l in lines),
            "expected_views_low": tot["low"],
            "expected_views_likely": tot["likely"],
            "expected_views_high": tot["high"],
            "inr_per_1000_views_likely": round(spent / max(tot["likely"], 1) * 1000, 1),
            "range_note": "low/high are each creator's 10th/90th percentile added up, a cautious 80% range",
        },
        "trends": s.trends,
        "conflicts": surfaced_conflicts,
        "given_up": [{"creator_id": c, "value_per_1000_inr": float(r["value_per_1000_inr"]),
                      "why_not": r["why_not"]} for c, r in given_up.iterrows()],
        "biggest_creator_not_picked": [{"creator_id": c, "subscribers": int(r["subscribers"]),
                                        "why_not": r["why_not"]} for c, r in biggest_unpicked.iterrows()],
        "risks": risks[:6],
        "labels": {"prices": allocator.PRICE_LABEL,
                   "predictions": predictions_source,
                   "data": _data_label()},
        "manager_changes": {"include": sorted(s.include), "exclude": sorted(s.exclude)},
        "approved": s.approved,
    }
    return s.plan


def diff(old: dict, new: dict) -> dict:
    o = {l["creator_id"]: l for l in old["lines"]}
    n = {l["creator_id"]: l for l in new["lines"]}
    changes = []
    for c in sorted(set(o) | set(n)):
        a, b = o.get(c), n.get(c)
        pa, pb = (a["posts"] if a else 0), (b["posts"] if b else 0)
        if pa != pb:
            changes.append({"creator_id": c, "posts_before": pa, "posts_after": pb,
                            "spend_before_inr": a["spend_inr"] if a else 0,
                            "spend_after_inr": b["spend_inr"] if b else 0})
    return {
        "budget_before_inr": old["budget_inr"], "budget_after_inr": new["budget_inr"],
        "likely_views_before": old["totals"]["expected_views_likely"],
        "likely_views_after": new["totals"]["expected_views_likely"],
        "changes": changes,
    }


def creator_card(s: Session, cid: str) -> dict | None:
    t = getattr(s, "cand_scored", None)
    if t is None or not cid:
        return None
    cid = cid.upper()
    if cid not in t.index:
        return None
    r = t.loc[cid]
    return {
        "creator_id": cid, "tier": r["tier"], "subscribers": int(r["subscribers"]),
        "price_per_post_inr_simulated": int(r["price"]),
        "views_low": int(r["views_p10"]), "views_likely": int(r["views_p50"]), "views_high": int(r["views_p90"]),
        "topic": r["topic"], "topic_trend": r["topic_label"],
        "topic_lift": float(r["topic_lift"]), "topic_posts": int(r["topic_posts"]),
        "brand_fit": float(r["brand_fit"]), "content_tags": list(r["content_tags"] or []),
        "auditor_flags": list(r["reasons"]), "status": r["status"], "status_reason": r["status_reason"],
        "value_rank": None if pd.isna(r["rank"]) else int(r["rank"]),
        "expected_views_per_1000_inr": float(r["value_per_1000_inr"]),
        "posts_in_plan": int(r["posts"]), "why_not": r["why_not"],
        "lifetime_uploads": int(r["lifetime_uploads"]) if "lifetime_uploads" in r and pd.notna(r["lifetime_uploads"]) else None,
        "activity_status": str(r["activity_status"]) if "activity_status" in r and pd.notna(r["activity_status"]) else "active",
        "days_since_last_post": round(float(r["days_since_last_post"]), 1) if "days_since_last_post" in r and pd.notna(r["days_since_last_post"]) else None,
        "posts_last_30d": int(r["posts_last_30d"]) if "posts_last_30d" in r and pd.notna(r["posts_last_30d"]) else 0,
    }
