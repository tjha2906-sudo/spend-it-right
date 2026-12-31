"""Section 3: Trend Scout (statsmodels Holt damped trend + Dec 2026 posting volume)."""
import numpy as np
import pandas as pd
import pytest

from agents import trend_scout
from brain import data
from brain.contracts import Topic
from tests.conftest import make_synthetic_videos


def _build_monthly_vids(months: int = 24, on_topic_counts: list[int] | None = None, end: str = "2026-11-28"):
    end_ts = pd.Timestamp(end, tz="UTC")
    start_month = (end_ts.tz_localize(None).to_period("M") - (months - 1)).to_timestamp().tz_localize("UTC")
    rows = []
    if on_topic_counts is None:
        on_topic_counts = [5] * months
    vid_i = 0
    for m_idx in range(months):
        m_dt = start_month + pd.DateOffset(months=m_idx)
        # Always include baseline beauty posts every month
        for b in range(10):
            vid_i += 1
            rows.append({
                "video_id": f"b_{vid_i}",
                "creator_id": "C001",
                "published_at": m_dt + pd.Timedelta(days=min(b, 25)),
                "title": f"general beauty vlog {b}",
                "views": 10_000.0,
                "likes": 500.0,
                "comments": 50.0,
                "subscribers": 50_000.0,
            })
        for k in range(on_topic_counts[m_idx]):
            vid_i += 1
            rows.append({
                "video_id": f"t_{vid_i}",
                "creator_id": "C001",
                "published_at": m_dt + pd.Timedelta(days=min(k, 25)),
                "title": f"sunscreen spf review {k}",
                "views": 10_000.0,
                "likes": 500.0,
                "comments": 50.0,
                "subscribers": 50_000.0,
            })
    return make_synthetic_videos(rows)


class TestSparseAndUnmatchedTopics:
    def test_unmatched_and_empty_keywords_return_unknown(self, monkeypatch):
        vids = _build_monthly_vids(months=12, on_topic_counts=[4] * 12)
        monkeypatch.setattr(data, "videos", lambda: vids)
        monkeypatch.setattr(data, "recent_dec_titles", lambda: pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"]))

        out = trend_scout.score_topics([
            Topic(name="nope", keywords=["zzzznonexistent"]),
            Topic(name="empty", keywords=[]),
        ])
        for item in out:
            assert item.label == "unknown"
            assert item.growth is None
            assert item.recent_posts == 0

    def test_fewer_than_min_recent_posts_returns_unknown(self, monkeypatch):
        # Only 7 on-topic posts across the last 90 days (< MIN_RECENT_POSTS = 8)
        counts = [4] * 21 + [2, 2, 3]
        vids = _build_monthly_vids(months=24, on_topic_counts=counts)
        monkeypatch.setattr(data, "videos", lambda: vids)
        monkeypatch.setattr(data, "recent_dec_titles", lambda: pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"]))

        res = trend_scout.score_topics([Topic(name="spf", keywords=["sunscreen"])])[0]
        assert res.recent_posts < trend_scout.MIN_RECENT_POSTS
        assert res.label == "unknown"
        assert res.growth is None

    def test_fewer_than_min_active_months_returns_unknown(self, monkeypatch):
        # Only 3 non-zero months (< MIN_ACTIVE_MONTHS = 6), even though recent posts >= 8
        counts = [0] * 21 + [4, 4, 4]
        vids = _build_monthly_vids(months=24, on_topic_counts=counts)
        monkeypatch.setattr(data, "videos", lambda: vids)
        monkeypatch.setattr(data, "recent_dec_titles", lambda: pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"]))

        res = trend_scout.score_topics([Topic(name="spf", keywords=["sunscreen"])])[0]
        assert res.recent_posts >= trend_scout.MIN_RECENT_POSTS
        assert res.label == "unknown"
        assert res.growth is None

    def test_zero_recent_three_month_mean_returns_unknown(self):
        idx = pd.period_range(end="2026-11", periods=24, freq="M")
        s = pd.Series([0.2] * 21 + [0.0, 0.0, 0.0], index=idx)
        assert trend_scout._forecast_growth(s) is None


class TestHoltFallback:
    def test_holt_optimizer_failure_triggers_heuristic_fallback(self, monkeypatch):
        orig_fit = trend_scout.Holt.fit
        calls = []

        def _flaky_fit(self, *args, **kwargs):
            calls.append(kwargs.get("optimized"))
            if kwargs.get("optimized", False):
                raise RuntimeError("optimizer failed to converge")
            return orig_fit(self, *args, **kwargs)

        monkeypatch.setattr(trend_scout.Holt, "fit", _flaky_fit)
        idx = pd.period_range(end="2026-11", periods=24, freq="M")
        series = pd.Series(np.linspace(0.05, 0.25, 24), index=idx)

        g = trend_scout._forecast_growth(series)
        assert g is not None
        assert -0.8 <= g <= 1.5
        assert True in calls and False in calls


class TestDecVolumeSignalAndBlending:
    def test_empty_dec_titles_returns_zero_none(self):
        vids = _build_monthly_vids(months=6)
        empty_dec = pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"])
        assert trend_scout._dec_volume_signal(vids, empty_dec, ["sunscreen"]) == (0, None)

    def test_dec_signal_requires_no_views_column_and_gates_sparse_counts(self):
        vids = _build_monthly_vids(months=6, on_topic_counts=[4] * 6, end="2026-11-28")
        # Only 2 Dec on-topic posts (< 3) and NO 'views' column at all
        dec_sparse = pd.DataFrame({
            "creator_id": ["C001"] * 5,
            "published_at": pd.to_datetime(["2026-12-10", "2026-12-12", "2026-12-15", "2026-12-18", "2026-12-20"], utc=True),
            "title": ["sunscreen post", "spf post", "hair video", "makeup video", "nail video"],
            "title_l": ["sunscreen post", "spf post", "hair video", "makeup video", "nail video"],
        })
        assert "views" not in dec_sparse.columns
        dec_n, vol_g = trend_scout._dec_volume_signal(vids, dec_sparse, ["sunscreen", "spf"])
        assert dec_n == 2
        assert vol_g is None

    def test_dec_signal_zero_prev_share_returns_none(self):
        vids = _build_monthly_vids(months=6, on_topic_counts=[0] * 6, end="2026-11-28")
        dec = pd.DataFrame({
            "creator_id": ["C001"] * 5,
            "published_at": pd.to_datetime(["2026-12-10", "2026-12-12", "2026-12-15", "2026-12-18", "2026-12-20"], utc=True),
            "title": ["sunscreen"] * 5,
            "title_l": ["sunscreen"] * 5,
        })
        dec_n, vol_g = trend_scout._dec_volume_signal(vids, dec, ["sunscreen"])
        assert dec_n == 5
        assert vol_g is None

    def test_dec_signal_clips_extreme_spike(self):
        # Prior 90d has very low share (~1/30), Dec has 100% share -> clipped to +1.5
        vids = _build_monthly_vids(months=6, on_topic_counts=[0, 0, 0, 0, 0, 1], end="2026-11-28")
        dec = pd.DataFrame({
            "creator_id": ["C001"] * 10,
            "published_at": pd.date_range("2026-12-05", periods=10, freq="D", tz="UTC"),
            "title": ["sunscreen"] * 10,
            "title_l": ["sunscreen"] * 10,
        })
        dec_n, vol_g = trend_scout._dec_volume_signal(vids, dec, ["sunscreen"])
        assert dec_n == 10
        assert vol_g == 1.5

    def test_75_25_blending_with_dec_clipping(self, monkeypatch):
        vids = _build_monthly_vids(months=24, on_topic_counts=[5] * 24)
        monkeypatch.setattr(data, "videos", lambda: vids)
        monkeypatch.setattr(data, "recent_dec_titles", lambda: pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"]))
        monkeypatch.setattr(trend_scout, "_forecast_growth", lambda s: 0.40)
        monkeypatch.setattr(trend_scout, "_dec_volume_signal", lambda v, d, k: (10, 1.5))

        res = trend_scout.score_topics([Topic(name="spf", keywords=["sunscreen"])])[0]
        # 0.75 * 0.40 + 0.25 * clip(1.5, -0.5, 1.0) = 0.30 + 0.25 = 0.55
        assert res.growth == 0.55
        assert res.label == "rising"

        # Negative clipping at -0.5 for dec_vol_g inside blend
        monkeypatch.setattr(trend_scout, "_dec_volume_signal", lambda v, d, k: (3, -0.8))
        res_neg = trend_scout.score_topics([Topic(name="spf", keywords=["sunscreen"])])[0]
        # 0.75 * 0.40 + 0.25 * (-0.5) = 0.30 - 0.125 = 0.175 -> round(0.175, 2) = 0.18 (or 0.17 banker's)
        expected = round(float(np.clip(0.75 * 0.40 + 0.25 * (-0.5), -0.8, 1.5)), 2)
        assert res_neg.growth == expected


class TestLabelBoundaries:
    @pytest.mark.parametrize("growth,expected_label", [
        (0.10, "rising"),
        (0.09, "flat"),
        (-0.09, "flat"),
        (-0.10, "falling"),
    ])
    def test_exact_label_boundaries(self, monkeypatch, growth, expected_label):
        vids = _build_monthly_vids(months=24, on_topic_counts=[5] * 24)
        monkeypatch.setattr(data, "videos", lambda: vids)
        monkeypatch.setattr(data, "recent_dec_titles", lambda: pd.DataFrame(columns=["creator_id", "published_at", "title", "title_l"]))
        monkeypatch.setattr(trend_scout, "_forecast_growth", lambda s: growth)
        monkeypatch.setattr(trend_scout, "_dec_volume_signal", lambda v, d, k: (0, None))

        res = trend_scout.score_topics([Topic(name="spf", keywords=["sunscreen"])])[0]
        assert res.growth == growth
        assert res.label == expected_label
