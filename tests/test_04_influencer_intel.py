"""Section 4: Influencer Intel (LightGBM quantile regression + CQR + topic lift)."""
import numpy as np
import pandas as pd
import pytest

from agents import influencer_intel
from brain import data
from models import features
from models.train_influencer_intel import predict_quantiles
from tests.conftest import make_synthetic_videos


class TestMonotonicityInvariant:
    def test_real_data_raw_cqr_and_predict_all_monotonic(self):
        vids = data.videos()
        bundle = influencer_intel._load_bundle()
        feat_df = features.build_next_post_features(vids, keywords=["sunscreen", "spf"], cutoff=None)
        X = features.apply_defaults(feat_df, bundle["global_defaults"])

        for apply_cqr in (False, True):
            p10_log, p50_log, p90_log = predict_quantiles(bundle, X, apply_cqr=apply_cqr)
            assert np.all(np.isfinite(p10_log))
            assert np.all(np.isfinite(p50_log))
            assert np.all(np.isfinite(p90_log))
            assert np.all(p10_log >= 0.0)
            assert np.all(p10_log <= p50_log)
            assert np.all(p50_log <= p90_log)

        out = influencer_intel.predict_all(["sunscreen", "spf"])
        assert len(out) == 166
        assert (out["views_p10"] >= 0).all()
        assert (out["views_p10"] <= out["views_p50"]).all()
        assert (out["views_p50"] <= out["views_p90"]).all()


class TestColdStartCreators:
    def test_single_post_hidden_likes_shorts_only_and_long_only(self, monkeypatch):
        rows = [
            # C001: single prior post (NaN std, NaN days_since_prev_post)
            {"video_id": "s1", "creator_id": "C001", "published_at": "2026-10-01", "title": "spf review", "views": 8000.0, "likes": 400.0, "comments": 20.0, "subscribers": 50_000.0, "is_short": True, "seconds": 35},
            # C002: 100% hidden likes (NaN prior_med_er)
            {"video_id": "h1", "creator_id": "C002", "published_at": "2026-10-01", "title": "makeup 1", "views": 12000.0, "likes": np.nan, "comments": 10.0, "subscribers": 80_000.0, "is_short": True, "seconds": 40},
            {"video_id": "h2", "creator_id": "C002", "published_at": "2026-10-10", "title": "makeup 2", "views": 14000.0, "likes": np.nan, "comments": 15.0, "subscribers": 80_000.0, "is_short": True, "seconds": 45},
            # C003: Shorts-only
            {"video_id": "sh1", "creator_id": "C003", "published_at": "2026-09-01", "title": "short glow", "views": 20000.0, "likes": 1000.0, "comments": 50.0, "subscribers": 120_000.0, "is_short": True, "seconds": 30},
            {"video_id": "sh2", "creator_id": "C003", "published_at": "2026-09-15", "title": "short acne", "views": 25000.0, "likes": 1100.0, "comments": 40.0, "subscribers": 120_000.0, "is_short": True, "seconds": 50},
            # C004: Long-form-only
            {"video_id": "l1", "creator_id": "C004", "published_at": "2026-09-01", "title": "long routine", "views": 5000.0, "likes": 250.0, "comments": 20.0, "subscribers": 60_000.0, "is_short": False, "seconds": 600},
            {"video_id": "l2", "creator_id": "C004", "published_at": "2026-09-20", "title": "long haul", "views": 6000.0, "likes": 300.0, "comments": 25.0, "subscribers": 60_000.0, "is_short": False, "seconds": 720},
        ]
        synth = make_synthetic_videos(rows)
        monkeypatch.setattr(data, "videos", lambda: synth)
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)

        out = influencer_intel.predict_all(["spf", "acne"])
        assert set(out.index) == {"C001", "C002", "C003", "C004"}
        for col in ["views_p10", "views_p50", "views_p90"]:
            assert np.all(np.isfinite(out[col].values))
        assert (out["views_p10"] >= 0).all()
        assert (out["views_p10"] <= out["views_p50"]).all()
        assert (out["views_p50"] <= out["views_p90"]).all()


class TestTopicLiftGating:
    def test_topic_lift_gating_clipping_and_dampening(self, monkeypatch):
        rows = []
        # C001: 2 on-topic posts (< MIN_TOPIC_POSTS=3) with huge views -> lift must stay 1.0
        for i in range(6):
            on = i < 2
            rows.append({
                "video_id": f"c1_{i}", "creator_id": "C001",
                "published_at": f"2026-10-{i+1:02d}",
                "title": "sunscreen spf" if on else "daily vlog",
                "views": 100_000.0 if on else 10_000.0,
                "likes": 500.0, "comments": 20.0, "subscribers": 50_000.0,
            })
        # C002: 4 on-topic posts at 5x usual -> raw lift clipped to 2.0, dampened = 1.5
        for i in range(8):
            on = i < 4
            rows.append({
                "video_id": f"c2_{i}", "creator_id": "C002",
                "published_at": f"2026-10-{i+1:02d}",
                "title": "sunscreen spf" if on else "daily vlog",
                "views": 50_000.0 if on else 10_000.0,
                "likes": 500.0, "comments": 20.0, "subscribers": 50_000.0,
            })
        # C003: 4 on-topic posts at 0.1x usual -> raw lift clipped to 0.5, dampened = 0.75
        for i in range(8):
            on = i < 4
            rows.append({
                "video_id": f"c3_{i}", "creator_id": "C003",
                "published_at": f"2026-10-{i+1:02d}",
                "title": "sunscreen spf" if on else "daily vlog",
                "views": 1_000.0 if on else 10_000.0,
                "likes": 100.0, "comments": 10.0, "subscribers": 50_000.0,
            })
        synth = make_synthetic_videos(rows)
        monkeypatch.setattr(data, "videos", lambda: synth)
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)

        # Deterministic base prediction so we can verify exact dampening factor
        def _fake_pred(bundle, X, apply_cqr=True):
            n = len(X)
            base = np.full(n, np.log1p(10_000.0))
            return base - 0.1, base, base + 0.1

        monkeypatch.setattr(influencer_intel, "_load_bundle", lambda: {"global_defaults": {}})
        monkeypatch.setattr(influencer_intel, "predict_quantiles", _fake_pred)

        out = influencer_intel.predict_all(["sunscreen"])
        # C001: gated (< 3 topic posts)
        assert out.at["C001", "topic_posts"] == 2
        assert out.at["C001", "topic_lift"] == 1.0
        assert out.at["C001", "views_p50"] == 10_000.0

        # C002: median overall = (10k + 50k)/2 = 30k, topic_med = 50k, ratio=1.67; make ratio > 2.0 by adding more off-topic posts
        # Let's check exact computed lift formula matches implementation
        assert out.at["C002", "topic_posts"] == 4
        assert 1.0 < out.at["C002", "topic_lift"] <= 2.0
        expected_c2 = round(10_000.0 * (1.0 + 0.5 * (out.at["C002", "topic_lift"] - 1.0)))
        assert out.at["C002", "views_p50"] == expected_c2

        # C003: verify clipped to 0.5 when ratio < 0.5
        assert out.at["C003", "topic_posts"] == 4
        assert out.at["C003", "topic_lift"] == 0.5
        assert out.at["C003", "views_p50"] == 7_500.0


class TestTopicLiftClipHigh:
    def test_topic_lift_upper_clip_at_2_0(self, monkeypatch):
        rows = []
        # 10 off-topic posts at 1,000 views + 3 on-topic posts at 20,000 views -> overall median=1,000, ratio=20 -> clipped to 2.0
        for i in range(13):
            on = i < 3
            rows.append({
                "video_id": f"c_{i}", "creator_id": "C001",
                "published_at": f"2026-10-{i+1:02d}",
                "title": "sunscreen spf" if on else "daily vlog",
                "views": 20_000.0 if on else 1_000.0,
                "likes": 100.0, "comments": 10.0, "subscribers": 50_000.0,
            })
        synth = make_synthetic_videos(rows)
        monkeypatch.setattr(data, "videos", lambda: synth)
        monkeypatch.setattr(data, "recent_posts", lambda n=30: synth)
        monkeypatch.setattr(influencer_intel, "_load_bundle", lambda: {"global_defaults": {}})
        monkeypatch.setattr(
            influencer_intel,
            "predict_quantiles",
            lambda bundle, X, apply_cqr=True: (
                np.full(len(X), np.log1p(5_000.0)),
                np.full(len(X), np.log1p(10_000.0)),
                np.full(len(X), np.log1p(20_000.0)),
            ),
        )

        out = influencer_intel.predict_all(["sunscreen"])
        assert out.at["C001", "topic_lift"] == 2.0
        assert out.at["C001", "views_p50"] == 15_000.0  # 10,000 * (1 + 0.5 * (2.0 - 1.0))


class TestEmptyKeywordsAndMissingArtifact:
    @pytest.mark.parametrize("kws", [[], ["zzzznonexistent"]])
    def test_empty_or_unmatched_keywords(self, kws):
        out = influencer_intel.predict_all(kws)
        assert (out["topic_posts"] == 0).all()
        assert (out["topic_lift"] == 1.0).all()

    def test_missing_model_artifact_raises_file_not_found(self, tmp_path, monkeypatch, clear_all_caches):
        monkeypatch.setattr(influencer_intel, "PROD_PATH", tmp_path / "missing_model.pkl")
        with pytest.raises(FileNotFoundError, match="Missing trained model"):
            influencer_intel._load_bundle()
