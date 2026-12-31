"""Section 6: Conflict Resolver rules and exact boundary checks."""
import numpy as np
import pytest

from brain import resolver
from tests.conftest import make_synthetic_candidates


class TestResolverRules:
    def test_rule_1_anomaly_and_poor_fit_excluded(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "anomaly": True, "reasons": ["unusual spike"], "brand_fit": 0.29, "trend_boost": 1.20},
        ])
        out, conflicts = resolver.resolve(cand)
        assert out.at["C001", "status"] == "excluded"
        assert len(conflicts) == 1
        assert conflicts[0]["rule"] == "exclude_unverified_and_poor_fit"

    def test_rule_2_anomaly_fit_boundary_and_rising_trend_boundary(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "anomaly": True, "reasons": ["likes hidden"], "brand_fit": 0.30, "trend_boost": 1.05, "topic_growth": 0.10},
        ])
        out, conflicts = resolver.resolve(cand)
        assert out.at["C001", "status"] == "cautious"
        assert len(conflicts) == 1
        assert conflicts[0]["rule"] == "hot_topic_vs_unverified_numbers"
        assert "+10%" in conflicts[0]["trend_scout"]

    def test_rule_3_anomaly_fit_ok_and_trend_below_threshold(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "anomaly": True, "reasons": ["wide swing"], "brand_fit": 0.30, "trend_boost": 1.04, "topic_growth": 0.08},
        ])
        out, conflicts = resolver.resolve(cand)
        assert out.at["C001", "status"] == "cautious"
        assert len(conflicts) == 1
        assert conflicts[0]["rule"] == "unverified_numbers"

    @pytest.mark.parametrize("growth", [np.nan, None])
    def test_nan_or_none_topic_growth_does_not_crash(self, growth):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "anomaly": True, "reasons": ["dormant"], "brand_fit": 0.60, "trend_boost": 1.00, "topic_growth": growth, "topic_label": "unknown"},
        ])
        out, conflicts = resolver.resolve(cand)
        assert out.at["C001", "status"] == "cautious"
        assert len(conflicts) == 1
        assert "%" not in conflicts[0]["trend_scout"]

    def test_non_anomalous_creators_stay_ok_zero_conflicts(self):
        cand = make_synthetic_candidates([
            {"creator_id": "C001", "anomaly": False, "brand_fit": 0.10},
            {"creator_id": "C002", "anomaly": False, "brand_fit": 0.90},
        ])
        out, conflicts = resolver.resolve(cand)
        assert (out["status"] == "ok").all()
        assert conflicts == []
