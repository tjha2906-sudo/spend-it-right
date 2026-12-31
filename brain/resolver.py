"""Settles disagreements between agents with fixed, written rules. Every rule that fires is logged."""
import pandas as pd

RISING_BOOST = 1.05
POOR_FIT = 0.3


def resolve(cand: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """cand needs: anomaly, reasons, brand_fit, trend_boost, topic, topic_label, topic_growth, views_p50."""
    cand = cand.copy()
    records = []
    for cid, r in cand[cand["anomaly"]].iterrows():
        auditor_says = "; ".join(r["reasons"])
        trend_says = (f"topic '{r['topic']}' is {r['topic_label']}"
                      + (f" ({r['topic_growth']:+.0%} vs beauty overall)" if pd.notna(r["topic_growth"]) else ""))
        if r["brand_fit"] < POOR_FIT:
            cand.at[cid, "status"] = "excluded"
            cand.at[cid, "status_reason"] = "numbers need checking and fit with the brand is weak"
            rule, effect = "exclude_unverified_and_poor_fit", "left out of the plan"
        elif r["trend_boost"] >= RISING_BOOST:
            cand.at[cid, "status"] = "cautious"
            cand.at[cid, "status_reason"] = "riding a growing topic, but numbers need checking"
            rule = "hot_topic_vs_unverified_numbers"
            effect = "kept, but scored on the LOW end of the range and capped at 10% of budget until checked"
        else:
            cand.at[cid, "status"] = "cautious"
            cand.at[cid, "status_reason"] = "numbers need checking"
            rule = "unverified_numbers"
            effect = "scored on the LOW end of the range and capped at 10% of budget until checked"
        records.append({
            "creator_id": cid,
            "trend_scout": trend_says,
            "influencer_intel": f"likely {int(r['views_p50']):,} views per post",
            "campaign_auditor": auditor_says,
            "rule": rule,
            "decision": effect,
            "note": "a flag means 'check before paying', not an accusation",
        })
    return cand, records