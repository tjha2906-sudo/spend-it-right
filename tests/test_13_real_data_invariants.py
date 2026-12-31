"""Section 13 (supplementary): end-to-end invariants on the REAL data/model artifacts (read-only).

Nothing here modifies clean_videos.csv / creator_activity.csv / recent_dec_titles.csv / models/*.pkl.
No Gemini calls are made (build_candidates / allocate / make_plan are pure code).
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from agents import trend_scout
from brain import allocator, data, planner
from brain.contracts import GoalSpec, Topic

ROOT = Path(__file__).resolve().parent.parent


def _goal(creator_type: str = "micro", budget: int = 1_000_000) -> GoalSpec:
    return GoalSpec(
        product="sunscreen", audience="college students",
        topics=[Topic(name="sunscreen & spf", keywords=["sunscreen", "spf", "sun protection", "tan"]),
                Topic(name="skincare routine", keywords=["skincare", "skin care", "routine", "serum", "moisturi"]),
                Topic(name="oily & acne skin", keywords=["oily skin", "acne", "pimple", "glow"])],
        creator_type=creator_type, avoid=["bleach", "tanning"], budget_inr=budget,
    )


@pytest.fixture(scope="module")
def real_pool():
    cand, conflicts, trends = planner.build_candidates(_goal())
    return cand, conflicts, trends


# --------------------------------------------------------------------------- companion-CSV integrity
class TestCompanionCsvIntegrity:
    def test_dec_titles_csv_contains_no_view_counts(self):
        """Dec-2026 signal must be posting-volume only: no views/likes/comments columns on disk."""
        cols = list(pd.read_csv(ROOT / "recent_dec_titles.csv", nrows=0).columns)
        assert cols == ["creator_id", "published_at", "title"]

    def test_dec_titles_disjoint_from_stabilized_videos_and_use_same_codes(self):
        vids, dec = data.videos(), data.recent_dec_titles()
        assert set(dec["creator_id"]) <= set(vids["creator_id"])
        assert dec["published_at"].min() >= vids["published_at"].max()  # no time overlap => no double counting
        key = lambda d: set(zip(d["creator_id"], d["published_at"], d["title"]))
        assert key(dec) & key(vids) == set()

    def test_activity_csv_aligned_with_video_codes_and_thresholds(self):
        vids, act = data.videos(), data.creator_activity()
        assert set(act.index) == set(vids["creator_id"])
        last_vid = vids.groupby("creator_id")["published_at"].max()
        assert (act["last_post_at"].reindex(last_vid.index) >= last_vid).all()
        for cid, r in act.iterrows():
            d = r["days_since_last_post"]
            expected = "active" if d <= 30 else ("slowing" if d <= 60 else "dormant")
            assert r["activity_status"] == expected, f"{cid}: {d}d -> {r['activity_status']}"

    def test_all_real_subscriber_counts_present_and_positive(self):
        subs = data.creators()["subscribers"]
        assert subs.notna().all() and (subs > 0).all()


# --------------------------------------------------------------------------- real candidate pool
class TestRealCandidatePool:
    def test_intel_range_monotonic_and_finite(self, real_pool):
        cand, _, _ = real_pool
        assert len(cand) == 166
        for c in ("views_p10", "views_p50", "views_p90"):
            assert np.isfinite(cand[c]).all()
        assert (cand["views_p10"] >= 0).all()
        assert (cand["views_p10"] <= cand["views_p50"]).all()
        assert (cand["views_p50"] <= cand["views_p90"]).all()

    def test_every_dormant_creator_is_flagged_with_dormancy_reason(self, real_pool):
        cand, _, _ = real_pool
        dormant = cand[cand["activity_status"] == "dormant"]
        assert len(dormant) == 8
        assert dormant["anomaly"].all()
        for cid, r in dormant.iterrows():
            assert any("dormant" in x for x in r["reasons"]), cid
        not_dormant = cand[cand["activity_status"] != "dormant"]
        assert not any("(dormant)" in x for rs in not_dormant["reasons"] for x in rs)

    def test_brand_fit_bounds_and_prices_follow_formula(self, real_pool):
        cand, _, _ = real_pool
        assert cand["brand_fit"].between(0.0, 1.0).all()
        assert (cand["price"] >= allocator.MIN_PRICE).all()
        assert (cand["price"] == cand["subscribers"].map(allocator.price_for)).all()
        assert cand["content_tags"].map(lambda t: 1 <= len(t) <= 3).all()

    def test_resolver_log_matches_statuses(self, real_pool):
        cand, conflicts, _ = real_pool
        anomalous = set(cand.index[cand["anomaly"]])
        assert {c["creator_id"] for c in conflicts} == anomalous
        for c in conflicts:
            st = cand.at[c["creator_id"], "status"]
            assert (c["rule"] == "exclude_unverified_and_poor_fit") == (st == "excluded")
            assert c["rule"] in {"exclude_unverified_and_poor_fit", "hot_topic_vs_unverified_numbers", "unverified_numbers"}
        assert (cand.loc[~cand["anomaly"], "status"] == "ok").all()

    def test_real_trends_are_bounded_and_label_consistent(self, real_pool):
        _, _, trends = real_pool
        assert len(trends) == 3
        for t in trends:
            if t["growth"] is None:
                assert t["label"] == "unknown"
            else:
                assert -0.8 <= t["growth"] <= 1.5
                assert t["label"] == ("rising" if t["growth"] >= 0.10 else "falling" if t["growth"] <= -0.10 else "flat")
            if t["dec_volume_growth"] is not None:
                assert -0.8 <= t["dec_volume_growth"] <= 1.5 and t["dec_posts"] >= 3

    def test_trend_scout_is_deterministic(self):
        topics = _goal().topics
        a = [t.model_dump() for t in trend_scout.score_topics(topics)]
        b = [t.model_dump() for t in trend_scout.score_topics(topics)]
        assert a == b


# --------------------------------------------------------------------------- allocator on real pool
def _check_allocation(lines, table, budget, forced):
    spent = sum(l["spend_inr"] for l in lines)
    assert spent <= max(budget, 0)
    assert (table["spend"] == table["posts"] * table["price"]).all()
    assert int(table["spend"].sum()) == spent
    for l in lines:
        assert 1 <= l["posts"] <= allocator.MAX_POSTS
        assert l["creator_id"].startswith("C") and l["status"] != "excluded"
        if l["creator_id"] not in forced:
            cap = allocator.CAUTIOUS_CAP_SHARE if l["status"] == "cautious" else allocator.CAP_SHARE
            assert l["spend_inr"] <= cap * budget + 1e-6, l
        assert l["expected_views_low"] <= l["expected_views_likely"] <= l["expected_views_high"]
    live = table[table["status"] != "excluded"]
    expect_used = live["views_p10"].where(live["status"] == "cautious", live["views_p50"])
    assert np.allclose(live["views_used"], expect_used)
    unpicked = table[table["posts"] == 0]
    assert (unpicked["why_not"].str.len() > 0).all()
    assert (table.loc[table["posts"] > 0, "why_not"] == "").all()


class TestAllocatorOnRealPool:
    @pytest.mark.parametrize("budget", [-50_000, 0, 4_000, 10_000, 16_000, 50_000, 300_000, 1_000_000, 10_000_000, 5_000_000_000])
    def test_hard_invariants_across_budgets(self, real_pool, budget):
        cand, _, _ = real_pool
        lines, table = allocator.allocate(cand, budget)
        _check_allocation(lines, table, budget, forced=set())
        if budget < allocator.MIN_PRICE / allocator.CAP_SHARE:  # < ~16,667: no creator can fit under the 30% cap
            assert lines == []
        if budget >= 5_000_000_000:
            eligible = (table["status"] != "excluded") & (table["price"] <= allocator.CAP_SHARE * budget)
            assert (table.loc[eligible & (table["status"] == "ok"), "posts"] == allocator.MAX_POSTS).all()

    def test_forced_includes_of_excluded_cautious_and_unknown_ids(self, real_pool):
        cand, _, _ = real_pool
        excluded = list(cand.index[cand["status"] == "excluded"][:3])
        cautious = list(cand.index[cand["status"] == "cautious"][:2])
        forced = set(excluded + cautious + ["C999"])
        budget = 1_000_000
        lines, table = allocator.allocate(cand, budget, include=forced)
        _check_allocation(lines, table, budget, forced=forced)
        for c in excluded + cautious:
            if table.at[c, "price"] <= budget:
                assert table.at[c, "posts"] >= 1, c
        assert "C999" not in table.index

    def test_exclude_everything_yields_empty_plan(self, real_pool):
        cand, _, _ = real_pool
        lines, table = allocator.allocate(cand, 1_000_000, exclude=set(cand.index))
        assert lines == [] and (table["posts"] == 0).all()
        assert (table["status"] == "excluded").all()

    def test_input_candidates_never_mutated(self, real_pool):
        cand, _, _ = real_pool
        before = cand[["status", "status_reason", "views_p50"]].copy()
        allocator.allocate(cand, 1_000_000, include={"C001"}, exclude={"C002"})
        pd.testing.assert_frame_equal(before, cand[["status", "status_reason", "views_p50"]])

    def test_repeat_post_decay_applied_to_line_views(self, real_pool):
        cand, _, _ = real_pool
        lines, table = allocator.allocate(cand, 10_000_000)
        multi = [l for l in lines if l["posts"] == 3]
        assert multi
        for l in multi[:10]:
            r = table.loc[l["creator_id"]]
            assert l["expected_views_likely"] == int(r["views_p50"] * 2.44)
            assert l["expected_views_low"] == int(r["views_p10"] * 2.44)


class TestPlanOnRealPool:
    def _session(self, budget=1_000_000):
        goal = _goal(budget=budget)
        sid, s = planner.new_session("Launch sunscreen", goal, budget)
        return s

    def test_plan_is_deterministic_and_self_consistent(self):
        s = self._session()
        p1 = planner.make_plan(s)
        p2 = planner.make_plan(s)
        assert p1["lines"] == p2["lines"]
        assert p1["spent_inr"] + p1["left_inr"] == p1["budget_inr"]
        assert p1["totals"]["posts"] == sum(l["posts"] for l in p1["lines"])
        assert p1["totals"]["expected_views_likely"] == sum(l["expected_views_likely"] for l in p1["lines"])
        assert len(p1["conflicts"]) <= 5 and len(p1["risks"]) <= 6 and len(p1["given_up"]) <= 3

    def test_plan_labels_do_not_go_stale(self):
        """Hard-coded data-provenance strings must match the actual files."""
        s = self._session()
        plan = planner.make_plan(s)
        label = plan["labels"]["data"]
        assert f"{len(data.videos()):,}" in label
        assert f"{len(data.recent_dec_titles()):,}" in label
        assert plan["as_of_date"] == str(data.activity_as_of().date())
        assert str(data.activity_as_of().date()) in label.replace("fetched ", "")  # fetch date shown in label

    def test_dormancy_reason_date_matches_data_as_of(self, real_pool):
        cand, _, _ = real_pool
        dormant_reason = next(x for rs in cand["reasons"] for x in rs if "dormant" in x)
        assert str(data.activity_as_of().date()) in dormant_reason

    def test_no_accusatory_language_in_any_conflict_or_reason(self, real_pool):
        cand, conflicts, _ = real_pool
        banned = re.compile(r"\b(fake|fraud|bots?|scam|cheat\w*)\b", re.I)
        blob = json.dumps(conflicts) + json.dumps([list(r) for r in cand["reasons"]])
        assert not banned.search(blob)
