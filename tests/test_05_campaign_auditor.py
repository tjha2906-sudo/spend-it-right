"""Section 5: Campaign Auditor (IsolationForest + TF-IDF LogisticRegression + dormancy check)."""
import re

import numpy as np
import pandas as pd
import pytest

from agents import campaign_auditor
from brain import data
from tests.conftest import make_synthetic_videos


def _synth_activity(ids: list[str], statuses: dict[str, tuple[str, float]]) -> pd.DataFrame:
    rows = []
    for cid in ids:
        st, days = statuses.get(cid, ("active", 5.0))
        rows.append({
            "creator_id": cid,
            "lifetime_uploads": 100,
            "last_post_at": pd.Timestamp("2026-12-28", tz="UTC") - pd.Timedelta(days=days),
            "days_since_last_post": days,
            "posts_last_30d": 0 if st == "dormant" else (1 if st == "slowing" else 5),
            "posts_last_7d": 0 if st != "active" else 2,
            "activity_status": st,
        })
    return pd.DataFrame(rows).set_index("creator_id")


def _make_auditor_dataset(hidden_shares: dict[str, float], zero_all: set[str] = frozenset()) -> pd.DataFrame:
    rows = []
    vid_i = 0
    for cid, h_share in hidden_shares.items():
        n_posts = 10
        n_hidden = int(round(n_posts * h_share))
        for p in range(n_posts):
            vid_i += 1
            is_zero = cid in zero_all
            views = 0.0 if is_zero else 10_000.0 + p * 500.0
            likes = np.nan if p < n_hidden else (0.0 if is_zero else 400.0 + p * 10.0)
            comments = 0.0 if is_zero else 20.0 + p
            subs = 0.0 if is_zero else 50_000.0
            rows.append({
                "video_id": f"a_{vid_i}",
                "creator_id": cid,
                "published_at": f"2026-11-{p + 1:02d}",
                "title": "sunscreen spf skincare routine" if p % 2 == 0 else "bleach tanning vlog",
                "views": views,
                "likes": likes,
                "comments": comments,
                "subscribers": subs,
            })
    return make_synthetic_videos(rows)


class TestHiddenLikesAndExplain:
    def test_hidden_likes_imputation_and_explain_suppression(self, monkeypatch):
        hidden_shares = {
            "C001": 0.0,
            "C002": 0.5,
            "C003": 0.8,
            "C004": 1.0,
            "C005": 0.0,
            "C006": 0.0,
        }
        synth = _make_auditor_dataset(hidden_shares)
        act = _synth_activity(list(hidden_shares.keys()), {})
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)
        monkeypatch.setattr(data, "creators", lambda: pd.DataFrame({"subscribers": synth.groupby("creator_id")["subscribers"].last()}))
        monkeypatch.setattr(data, "creator_activity", lambda: act)

        out = campaign_auditor.audit_all(["sunscreen", "spf"], ["bleach"])
        assert np.all(np.isfinite(out["anomaly_score"].values))
        assert np.all(np.isfinite(out["brand_fit"].values))

        # Direct _explain_anomaly checks for 0%, 50%, 80%, 100% hidden likes
        extreme_z = pd.Series({"log_er": -5.0, "log_cl": 5.0, "log_vps": 0.5, "log_spike": 0.5, "log_cv": 0.5})
        for share, expect_hidden_note, expect_er_suppressed in [
            (0.0, False, False),
            (0.5, False, False),
            (0.8, True, True),
            (1.0, True, True),
        ]:
            row = pd.Series({"likes_hidden_share": share, "engagement_rate": 0.001, "views_per_sub": 0.1, "spike": 2.0})
            reasons = campaign_auditor._explain_anomaly(row, extreme_z)
            joined = " ".join(reasons).lower()
            assert ("likes are hidden" in joined) is expect_hidden_note
            assert ("engagement rate" not in joined and "comment-to-like" not in joined) is expect_er_suppressed


class TestDivisionByZeroSafety:
    def test_zero_views_likes_comments_subscribers(self, monkeypatch):
        hidden_shares = {"C001": 0.0, "C002": 0.0, "C003": 0.0, "C004": 0.0}
        synth = _make_auditor_dataset(hidden_shares, zero_all={"C001"})
        act = _synth_activity(list(hidden_shares.keys()), {})
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)
        monkeypatch.setattr(data, "creators", lambda: pd.DataFrame({"subscribers": synth.groupby("creator_id")["subscribers"].last()}))
        monkeypatch.setattr(data, "creator_activity", lambda: act)

        out = campaign_auditor.audit_all(["sunscreen"], ["bleach"])
        assert np.all(np.isfinite(out["anomaly_score"].values))
        assert np.all((out["brand_fit"] >= 0.0) & (out["brand_fit"] <= 1.0))


class TestDormancyCheck:
    def test_dormant_always_flags_anomaly_slowing_and_active_do_not(self, monkeypatch):
        hidden_shares = {f"C{i:03d}": 0.0 for i in range(1, 9)}
        synth = _make_auditor_dataset(hidden_shares)
        act = _synth_activity(
            list(hidden_shares.keys()),
            {
                "C001": ("dormant", 90.0),
                "C002": ("slowing", 45.0),
                "C003": ("active", 5.0),
            },
        )
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)
        monkeypatch.setattr(data, "creators", lambda: pd.DataFrame({"subscribers": synth.groupby("creator_id")["subscribers"].last()}))
        monkeypatch.setattr(data, "creator_activity", lambda: act)

        out = campaign_auditor.audit_all(["sunscreen"], [])
        assert bool(out.at["C001", "anomaly"]) is True
        dorm_reasons = " ".join(out.at["C001", "reasons"]).lower()
        assert "dormant" in dorm_reasons
        assert "90 days" in dorm_reasons

        assert "dormant" not in " ".join(out.at["C002", "reasons"]).lower()
        assert "dormant" not in " ".join(out.at["C003", "reasons"]).lower()


class TestBrandFitTagsToneAndDeterminism:
    def test_brand_fit_bounds_with_heavy_avoid_and_empty_lists(self):
        out_heavy = campaign_auditor.audit_all(["sunscreen"], ["a", "e", "i", "o", "u"])
        assert ((out_heavy["brand_fit"] >= 0.0) & (out_heavy["brand_fit"] <= 1.0)).all()

        out_empty = campaign_auditor.audit_all([], [])
        assert ((out_empty["brand_fit"] >= 0.0) & (out_empty["brand_fit"] <= 1.0)).all()

    def test_content_tags_always_one_to_three_even_when_all_probs_low(self, monkeypatch):
        vec, _ = campaign_auditor._fit_content_classifier()

        class _LowProbClf:
            def predict_proba(self, X):
                return np.full((X.shape[0], len(campaign_auditor.TAG_NAMES)), 0.05)

        monkeypatch.setattr(campaign_auditor, "_fit_content_classifier", lambda: (vec, _LowProbClf()))
        out = campaign_auditor.audit_all(["sunscreen"], ["bleach"])
        lengths = out["content_tags"].apply(len)
        assert (lengths >= 1).all() and (lengths <= 3).all()

    def test_tone_invariant_no_accusatory_words(self):
        out = campaign_auditor.audit_all(["sunscreen", "spf"], ["bleach", "tanning"])
        banned = re.compile(r"\b(fake|fraud|bot|bots|scam)\b", re.I)
        for cid, reasons in out["reasons"].items():
            for r in reasons:
                assert not banned.search(r), f"Accusatory language for {cid}: {r}"

    def test_determinism_repeated_calls_identical(self):
        a = campaign_auditor.audit_all(["sunscreen", "spf"], ["bleach"])
        b = campaign_auditor.audit_all(["sunscreen", "spf"], ["bleach"])
        pd.testing.assert_series_equal(a["anomaly"], b["anomaly"])
        pd.testing.assert_series_equal(a["anomaly_score"], b["anomaly_score"])
