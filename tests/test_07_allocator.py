"""Section 7: Budget Allocator pricing, hard invariants, extreme scenarios, and why_not accuracy."""
import pytest

from brain import allocator
from tests.conftest import make_synthetic_candidates


class TestPricing:
    @pytest.mark.parametrize("subs,expected", [
        (0, 5_000),
        (10_000, 5_000),
        (49_999, 5_000),
        (55_000, 6_000),
        (65_000, 7_000),  # standard half-up rounding on 6500.0 -> 7000 (BUG-16 fix)
        (1_000_000, 100_000),
    ])
    def test_price_for_boundaries_and_rounding(self, subs, expected):
        assert allocator.price_for(subs) == expected


class TestHardInvariants:
    def test_post_factor_decay_values(self):
        assert allocator._post_factor(1) == pytest.approx(1.0)
        assert allocator._post_factor(2) == pytest.approx(1.8)
        assert allocator._post_factor(3) == pytest.approx(2.44)

    def test_scoring_uses_p10_for_cautious_p50_for_ok_and_tier_multiplier(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "ok", "views_p10": 1_000, "views_p50": 10_000, "tier_match": True, "price": 10_000, "brand_fit": 0.5, "trend_boost": 1.0},
            {"creator_id": "C002", "status": "cautious", "views_p10": 2_000, "views_p50": 50_000, "tier_match": True, "price": 10_000, "brand_fit": 0.5, "trend_boost": 1.0},
            {"creator_id": "C003", "status": "ok", "views_p10": 1_000, "views_p50": 10_000, "tier_match": False, "price": 10_000, "brand_fit": 0.5, "trend_boost": 1.0},
            {"creator_id": "C004", "status": "ok", "views_p10": 1_000, "views_p50": 10_000, "tier_match": True, "price": 10_000, "brand_fit": 0.09, "trend_boost": 1.0},
        ])
        scored = allocator.score(cand)
        assert scored.at["C001", "views_used"] == 10_000
        assert scored.at["C002", "views_used"] == 2_000
        assert scored.at["C003", "value_per_1000_inr"] == pytest.approx(scored.at["C001", "value_per_1000_inr"] * 0.6, abs=0.1)
        assert scored.at["C004", "status"] == "excluded"

    @pytest.mark.parametrize("budget", [50_000, 150_000, 500_000, 1_000_000])
    def test_allocation_hard_invariants(self, budget):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "ok", "price": 10_000, "views_p50": 30_000},
            {"creator_id": "C002", "status": "ok", "price": 20_000, "views_p50": 55_000},
            {"creator_id": "C003", "status": "cautious", "price": 5_000, "views_p10": 12_000, "views_p50": 60_000},
            {"creator_id": "C004", "status": "ok", "price": 40_000, "views_p50": 70_000},
            {"creator_id": "C005", "status": "ok", "price": 5_000, "brand_fit": 0.05},
        ])
        lines, table = allocator.allocate(cand, budget)
        spent = sum(l["spend_inr"] for l in lines)
        assert spent <= budget
        assert budget - spent >= 0
        for l in lines:
            assert 1 <= l["posts"] <= allocator.MAX_POSTS
            cap = allocator.CAUTIOUS_CAP_SHARE if l["status"] == "cautious" else allocator.CAP_SHARE
            assert l["spend_inr"] <= cap * budget + 1e-6


class TestExtremeAndTrickyScenarios:
    def test_zero_budget(self):
        cand = make_synthetic_candidates([{"creator_id": "C001", "price": 5_000}])
        lines, _ = allocator.allocate(cand, 0)
        assert lines == []

    def test_negative_budget(self):
        cand = make_synthetic_candidates([{"creator_id": "C001", "price": 5_000}])
        lines, _ = allocator.allocate(cand, -50_000)
        spent = sum(l["spend_inr"] for l in lines)
        assert spent == 0

    @pytest.mark.parametrize("tiny_budget", [4_000, 10_000, 16_000])
    def test_tiny_budgets_below_min_price_or_cap(self, tiny_budget):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "price": 5_000, "status": "ok"},
            {"creator_id": "C002", "price": 5_000, "status": "ok"},
        ])
        lines, table = allocator.allocate(cand, tiny_budget)
        assert lines == []
        assert (table["posts"] == 0).all()

    def test_huge_budget_terminates_at_max_posts(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "price": 10_000, "status": "ok"},
            {"creator_id": "C002", "price": 20_000, "status": "cautious"},
        ])
        lines, _ = allocator.allocate(cand, 500_000_000)
        assert len(lines) == 2
        for l in lines:
            assert l["posts"] == allocator.MAX_POSTS

    def test_force_include_excluded_cautious_over_cap_and_over_budget(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "excluded", "status_reason": "auditor excluded", "anomaly": True, "brand_fit": 0.05, "price": 10_000},
            {"creator_id": "C002", "status": "cautious", "price": 10_000, "views_p10": 1_000, "views_p50": 10_000},
            {"creator_id": "C003", "status": "ok", "price": 40_000, "views_p50": 10_000},  # > 30% of 100k
            {"creator_id": "C004", "status": "ok", "price": 200_000, "views_p50": 50_000},  # > 100k budget
        ])
        lines, table = allocator.allocate(cand, 100_000, include={"C001", "C002", "C003", "C004", "C999"})
        spent = sum(l["spend_inr"] for l in lines)
        assert spent <= 100_000
        assert table.at["C001", "posts"] >= 1
        assert table.at["C002", "posts"] >= 1
        assert table.at["C003", "posts"] >= 1
        assert table.at["C004", "posts"] == 0  # exceeds total budget

    def test_force_include_auditor_excluded_anomalous_should_retain_cautious_protection(self):
        """Force-including an anomalous auditor-excluded creator should not promote them to unflagged 'ok'."""
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "excluded", "status_reason": "numbers need checking and fit with the brand is weak", "anomaly": True, "brand_fit": 0.2, "price": 10_000},
        ])
        _, table = allocator.allocate(cand, 100_000, include={"C001"})
        assert table.at["C001", "status"] == "cautious"

    def test_include_and_exclude_same_creator_exclude_wins(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "ok", "price": 10_000},
        ])
        lines, table = allocator.allocate(cand, 100_000, include={"C001"}, exclude={"C001"})
        assert lines == []
        assert table.at["C001", "status"] == "excluded"
        assert table.at["C001", "why_not"] == "removed by the manager"

    def test_multiple_expensive_includes_never_exceed_budget(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "status": "ok", "price": 60_000},
            {"creator_id": "C002", "status": "ok", "price": 60_000},
        ])
        lines, _ = allocator.allocate(cand, 100_000, include={"C001", "C002"})
        spent = sum(l["spend_inr"] for l in lines)
        assert spent <= 100_000
        assert len(lines) == 1

    def test_exclude_all_eligible_returns_empty_plan(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "price": 10_000},
            {"creator_id": "C002", "price": 10_000},
        ])
        lines, table = allocator.allocate(cand, 100_000, exclude={"C001", "C002"})
        assert lines == []
        assert (table["posts"] == 0).all()


class TestWhyNotReasons:
    def test_why_not_reason_accuracy(self):
        cand = make_synthetic_candidates([
            # Three top-value creators costing 30k each -> exhaust 90k of 100k (10k remaining)
            {"creator_id": "C001", "price": 30_000, "views_p50": 300_000},
            {"creator_id": "C006", "price": 30_000, "views_p50": 300_000},
            {"creator_id": "C007", "price": 30_000, "views_p50": 300_000},
            # Excluded low fit
            {"creator_id": "C002", "price": 10_000, "brand_fit": 0.05},
            # Exceeds 30% cap (35k > 30k) for budget 100k
            {"creator_id": "C003", "price": 35_000, "views_p50": 500_000},
            # Lower value per rupee than picked (and price 15k > remaining 10k so not picked with leftover cash)
            {"creator_id": "C004", "price": 15_000, "views_p50": 15_000},
            # Same value as picked (10 views/₹) and within 30% cap (20k <= 30k), but > remaining 10k
            {"creator_id": "C005", "price": 20_000, "views_p50": 200_000},
        ])
        _, table = allocator.allocate(cand, 100_000)
        assert table.at["C001", "posts"] == 1
        assert table.at["C001", "why_not"] == ""
        assert "few recent posts" in table.at["C002", "why_not"]
        assert "30%" in table.at["C003", "why_not"]
        assert "lower expected views per rupee" in table.at["C004", "why_not"]
        assert "budget ran out" in table.at["C005", "why_not"]
