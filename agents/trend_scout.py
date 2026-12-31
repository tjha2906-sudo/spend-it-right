"""Trend Scout (Person 2) — statsmodels time-series forecasting.

For each topic, builds a monthly attention-share series over the last LOOKBACK_MONTHS
months ending at `data.as_of()`:

    attention_share(t) = sum(log1p(views) of on-topic posts in month t)
                         / sum(log1p(views) of all beauty posts in month t)

Dividing by all beauty posts cancels out the fact that newer videos have had less time
to collect views, and `log1p` prevents a single viral video from dominating a month.

A damped-trend Holt linear exponential smoothing model (statsmodels) forecasts the next
FORECAST_MONTHS months, and compares that forecast to the most recent 3 months.
"""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import Holt

from brain import data
from brain.contracts import Topic, TrendOut

SOURCE = "trend_scout (statsmodels Holt damped trend + Dec 2026 posting volume)"
LOOKBACK_MONTHS = 24
FORECAST_MONTHS = 2
MIN_RECENT_POSTS = 8     # minimum on-topic posts in the last 90 days
MIN_ACTIVE_MONTHS = 6    # minimum non-zero months needed to fit Holt


def _dec_volume_signal(
    vids: pd.DataFrame, dec_titles: pd.DataFrame, keywords: list[str]
) -> tuple[int, float | None]:
    """Compare Dec 2026 (last 30d) title posting share vs prior 90d — zero view counts used."""
    if dec_titles.empty:
        return 0, None
    all_t = pd.concat(
        [
            vids[["published_at", "title_l"]],
            dec_titles[["published_at", "title_l"]],
        ],
        ignore_index=True,
    )
    end_all = all_t["published_at"].max()
    dec_mask = all_t["published_at"] > end_all - pd.Timedelta(days=30)
    prev_mask = (all_t["published_at"] <= end_all - pd.Timedelta(days=30)) & (
        all_t["published_at"] > end_all - pd.Timedelta(days=120)
    )
    km = data.keyword_mask(all_t["title_l"], keywords)
    dec_n = int((km & dec_mask).sum())
    prev_n = int((km & prev_mask).sum())
    dec_share = dec_n / max(int(dec_mask.sum()), 1)
    prev_share = prev_n / max(int(prev_mask.sum()), 1)
    if dec_n >= 3 and prev_share > 0:
        vol_g = round(float(np.clip(dec_share / prev_share - 1.0, -0.8, 1.5)), 2)
    else:
        vol_g = None
    return dec_n, vol_g


def _monthly_attention_share(vids: pd.DataFrame, mask: pd.Series, end: pd.Timestamp) -> pd.Series:
    end_month = end.tz_convert("UTC").tz_localize(None).to_period("M")
    idx = pd.period_range(end=end_month, periods=LOOKBACK_MONTHS, freq="M")

    log_views = np.log1p(vids["views"].clip(lower=0).astype(float))
    months = vids["published_at"].dt.tz_convert("UTC").dt.tz_localize(None).dt.to_period("M")

    total_m = log_views.groupby(months).sum().reindex(idx, fill_value=0.0)
    topic_m = log_views[mask].groupby(months[mask]).sum().reindex(idx, fill_value=0.0)

    share = (topic_m / total_m.replace(0.0, np.nan)).fillna(0.0)
    return share.astype(float)


def _forecast_growth(series: pd.Series) -> float | None:
    non_zero = int((series > 0).sum())
    if non_zero < MIN_ACTIVE_MONTHS:
        return None

    recent_mean = float(series.iloc[-3:].mean())
    if recent_mean <= 0:
        return None

    values = series.values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = Holt(values, damped_trend=True, initialization_method="estimated")
            fit = model.fit(optimized=True)
            fc = np.asarray(fit.forecast(FORECAST_MONTHS), dtype=float)
            fc = np.clip(fc, 0.0, 1.0)
        except Exception:
            # Fallback to non-estimated initialization if optimizer struggles on sparse series
            model = Holt(values, damped_trend=True, initialization_method="heuristic")
            fit = model.fit(smoothing_level=0.4, smoothing_trend=0.2, damping_trend=0.8, optimized=False)
            fc = np.clip(np.asarray(fit.forecast(FORECAST_MONTHS), dtype=float), 0.0, 1.0)

    fc_mean = float(fc.mean())
    growth = float(np.clip(fc_mean / recent_mean - 1.0, -0.8, 1.5))
    return round(growth, 2)


def score_topics(topics: list[Topic]) -> list[TrendOut]:
    vids = data.videos()
    dec_titles = data.recent_dec_titles()
    end = data.as_of()
    recent_cutoff = end - pd.Timedelta(days=90)
    recent_flag = vids["published_at"] > recent_cutoff

    out: list[TrendOut] = []
    for t in topics:
        mask = data.keyword_mask(vids["title_l"], t.keywords)
        recent_posts = int((mask & recent_flag).sum())
        dec_n, dec_vol_g = _dec_volume_signal(vids, dec_titles, t.keywords)
        if recent_posts < MIN_RECENT_POSTS:
            out.append(TrendOut(
                topic=t.name, growth=None, label="unknown",
                recent_posts=recent_posts, dec_posts=dec_n,
                dec_volume_growth=dec_vol_g, source=SOURCE,
            ))
            continue

        share = _monthly_attention_share(vids, mask, end)
        holt_g = _forecast_growth(share)
        if holt_g is None:
            out.append(TrendOut(
                topic=t.name, growth=None, label="unknown",
                recent_posts=recent_posts, dec_posts=dec_n,
                dec_volume_growth=dec_vol_g, source=SOURCE,
            ))
            continue

        if dec_vol_g is not None:
            growth = round(float(np.clip(0.75 * holt_g + 0.25 * np.clip(dec_vol_g, -0.5, 1.0), -0.8, 1.5)), 2)
        else:
            growth = holt_g

        label = "rising" if growth >= 0.10 else "falling" if growth <= -0.10 else "flat"
        out.append(TrendOut(
            topic=t.name, growth=growth, label=label,
            recent_posts=recent_posts, dec_posts=dec_n,
            dec_volume_growth=dec_vol_g, source=SOURCE,
        ))
    return out
