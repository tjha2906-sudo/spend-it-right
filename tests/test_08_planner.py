"""Section 8: Planner orchestrator, diffs, risks, conflict prioritization, and session state."""
import numpy as np
import pandas as pd
import pytest

from brain import planner, pushback
from brain.contracts import GoalSpec
from tests.conftest import make_synthetic_candidates


class TestEmptyTopics:
    def test_build_candidates_handles_empty_goal_topics(self):
        goal = GoalSpec(product="serum", audience="adults", topics=[], creator_type="any", avoid=[], budget_inr=500_000)
        cand, conflicts, trends = planner.build_candidates(goal)
        assert trends == []
        assert (cand["topic"] == "none").all()
        assert len(cand) == 166


class TestDiff:
    def test_diff_tracks_budget_added_dropped_post_changes_and_noop(self):
        old = {
            "budget_inr": 1_000_000,
            "totals": {"expected_views_likely": 500_000},
            "lines": [
                {"creator_id": "C001", "posts": 2, "spend_inr": 20_000},
                {"creator_id": "C002", "posts": 1, "spend_inr": 10_000},
            ],
        }
        new = {
            "budget_inr": 600_000,
            "totals": {"expected_views_likely": 350_000},
            "lines": [
                {"creator_id": "C001", "posts": 1, "spend_inr": 10_000},
                {"creator_id": "C003", "posts": 2, "spend_inr": 30_000},
            ],
        }
        d = planner.diff(old, new)
        assert d["budget_before_inr"] == 1_000_000
        assert d["budget_after_inr"] == 600_000
        assert d["likely_views_before"] == 500_000
        assert d["likely_views_after"] == 350_000
        assert d["changes"] == [
            {"creator_id": "C001", "posts_before": 2, "posts_after": 1, "spend_before_inr": 20_000, "spend_after_inr": 10_000},
            {"creator_id": "C002", "posts_before": 1, "posts_after": 0, "spend_before_inr": 10_000, "spend_after_inr": 0},
            {"creator_id": "C003", "posts_before": 0, "posts_after": 2, "spend_before_inr": 0, "spend_after_inr": 30_000},
        ]

        d_noop = planner.diff(old, old)
        assert d_noop["changes"] == []


class TestCreatorCard:
    def test_valid_unknown_missing_table_and_lowercase(self, sample_goal_spec):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "price": 10_000},
        ])
        s = planner.Session(goal_text="test", goal=sample_goal_spec, budget=100_000, cand=cand)
        # Before make_plan (no cand_scored)
        assert planner.creator_card(s, "C001") is None

        planner.make_plan(s)
        card = planner.creator_card(s, "C001")
        assert card is not None and card["creator_id"] == "C001"
        assert planner.creator_card(s, "C999") is None

        # Strict case-normalization check (inconsistency with main.py creator endpoint)
        card_lower = planner.creator_card(s, "c001")
        assert card_lower is not None and card_lower["creator_id"] == "C001"


class TestRisksAndConflictPrioritization:
    def test_risks_generation_all_conditions_and_cap_of_6(self, sample_goal_spec):
        rows = [
            # Triggers topic_posts < 6, wide range > 5x, slowing with float days
            {"creator_id": "C001", "price": 10_000, "topic_posts": 3, "views_p10": 1_000, "views_p50": 5_000, "views_p90": 40_000, "activity_status": "slowing", "days_since_last_post": 42.3, "source": "trend_standin"},
            # Triggers topic_posts < 6, wide range > 5x, dormant with None days
            {"creator_id": "C002", "price": 10_000, "topic_posts": 2, "views_p10": 1_000, "views_p50": 5_000, "views_p90": 40_000, "activity_status": "dormant", "days_since_last_post": None, "source": "trend_standin"},
        ]
        cand = make_synthetic_candidates(rows)
        trends = [{"topic": "sunscreen & spf", "growth": -0.20, "label": "falling", "recent_posts": 10}]
        s = planner.Session(goal_text="test", goal=sample_goal_spec, budget=200_000, cand=cand, trends=trends)
        plan = planner.make_plan(s)
        assert len(plan["risks"]) <= 6
        assert len(plan["risks"]) == 6
        joined = " ".join(plan["risks"])
        assert "past posts on this topic" in joined
        assert "wide range" in joined
        assert "42 days (slowing)" in joined
        assert "30+ days (dormant)" in joined

    def test_conflict_prioritization_and_cap_of_5(self, sample_goal_spec):
        rows = [
            {"creator_id": "C001", "price": 10_000, "views_p50": 100_000, "status": "ok"},
            {"creator_id": "C002", "price": 10_000, "views_p50": 80_000, "status": "cautious", "views_p10": 2_000},
            {"creator_id": "C003", "price": 10_000, "views_p50": 50_000, "status": "cautious", "views_p10": 1_000},
            {"creator_id": "C004", "price": 10_000, "views_p50": 90_000, "status": "excluded"},
            {"creator_id": "C005", "price": 10_000, "views_p50": 70_000, "status": "excluded"},
            {"creator_id": "C006", "price": 10_000, "views_p50": 60_000, "status": "excluded"},
            {"creator_id": "C007", "price": 10_000, "views_p50": 40_000, "status": "excluded"},
            {"creator_id": "C008", "price": 10_000, "views_p50": 10_000, "status": "excluded"},
        ]
        cand = make_synthetic_candidates(rows)
        conflicts = [
            {"creator_id": "C008", "rule": "hot_topic_vs_unverified_numbers"},
            {"creator_id": "C004", "rule": "hot_topic_vs_unverified_numbers"},
            {"creator_id": "C005", "rule": "hot_topic_vs_unverified_numbers"},
            {"creator_id": "C006", "rule": "hot_topic_vs_unverified_numbers"},
            {"creator_id": "C007", "rule": "hot_topic_vs_unverified_numbers"},
            {"creator_id": "C002", "rule": "unverified_numbers"},  # in given_up
        ]
        s = planner.Session(goal_text="test", goal=sample_goal_spec, budget=100_000, cand=cand, conflicts=conflicts)
        plan = planner.make_plan(s)
        surfaced_ids = [c["creator_id"] for c in plan["conflicts"]]
        assert len(surfaced_ids) == 5
        # Primary (C002 in given_up) must come first, then hot_rest sorted by views_p50/price descending
        assert surfaced_ids[0] == "C002"
        assert surfaced_ids[1:] == ["C004", "C005", "C006", "C007"]


class TestApprovalStateInvariant:
    @pytest.mark.parametrize("mutation_msg", [
        "Cut budget to ₹50,000",
        "Drop C001",
        "Add C002",
        "Only micro creators",
    ])
    def test_modifying_plan_after_approval_resets_approved(self, mock_gemini_fact_grounded, monkeypatch, sample_goal_spec, mutation_msg):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "price": 10_000, "views_p50": 100_000},
            {"creator_id": "C002", "price": 10_000, "views_p50": 50_000},
        ])
        sid = "sess_approve"
        s = planner.Session(goal_text="sunscreen ₹100k", goal=sample_goal_spec, budget=100_000, cand=cand)
        planner.SESSIONS[sid] = s
        planner.make_plan(s)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)

        res_app = pushback.handle(sid, "Approve the plan")
        assert res_app["plan"]["approved"] is True
        assert s.approved is True

        res_mod = pushback.handle(sid, mutation_msg)
        assert s.approved is False
        assert res_mod["plan"]["approved"] is False
