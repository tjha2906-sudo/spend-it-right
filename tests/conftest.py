"""Shared pytest configuration, safety guards, and reusable synthetic fixtures."""
import json
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")  # silence joblib's wmic physical-core warning on Windows

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agents import campaign_auditor, influencer_intel
from brain import data, llm, planner
from brain.contracts import GoalSpec, PushIntent, Topic


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--run-live-llm",
        action="store_true",
        default=False,
        help="Run tests marked @pytest.mark.live_llm against the real Gemini API.",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if config.getoption("--run-live-llm"):
        return
    skip_live = pytest.mark.skip(reason="Skipped live Gemini test (pass --run-live-llm to run)")
    for item in items:
        if "live_llm" in item.keywords:
            item.add_marker(skip_live)


@pytest.fixture(autouse=True)
def block_live_llm_by_default(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any accidental live Gemini API call during offline test runs."""
    if "live_llm" in request.keywords:
        return

    def _blocked(*args, **kwargs):
        raise AssertionError("Unexpected live Gemini API call in offline test")

    monkeypatch.setattr(llm, "json_call", _blocked)
    monkeypatch.setattr(llm, "text_call", _blocked)
    monkeypatch.setattr(llm, "media_text_call", _blocked)
    monkeypatch.setattr(llm, "client", _blocked)


@pytest.fixture(autouse=True)
def clear_sessions():
    """Ensure session state never leaks between tests."""
    planner.SESSIONS.clear()
    yield
    planner.SESSIONS.clear()


@pytest.fixture
def clear_all_caches():
    """Clear lru_caches before and after tests that swap data files or model paths."""
    fns = [
        data.videos,
        data.creator_activity,
        data.recent_dec_titles,
        data.creators,
        influencer_intel._load_bundle,
        campaign_auditor._fit_content_classifier,
    ]
    for fn in fns:
        fn.cache_clear()
    yield
    for fn in fns:
        fn.cache_clear()


def make_synthetic_videos(
    rows_spec: list[dict] | None = None,
    *,
    n_creators: int = 2,
    posts_per_creator: int = 12,
    start_date: str = "2026-01-01",
    freq_days: int = 10,
) -> pd.DataFrame:
    """Build a deterministic videos DataFrame matching clean_videos.csv + brain.data.videos() schema."""
    if rows_spec is not None:
        df = pd.DataFrame(rows_spec).copy()
        df["published_at"] = pd.to_datetime(df["published_at"], utc=True)
        if "title_l" not in df.columns:
            df["title_l"] = df["title"].fillna("").astype(str).str.lower()
        if "duration" not in df.columns:
            df["duration"] = "PT45S"
        if "fetched_at" not in df.columns:
            df["fetched_at"] = "2026-12-28T00:00:00Z"
        if "is_beauty" not in df.columns:
            df["is_beauty"] = True
        if "seconds" not in df.columns:
            df["seconds"] = 45
        if "is_short" not in df.columns:
            df["is_short"] = True
        if "channel_id" not in df.columns:
            df["channel_id"] = "UC_SYNTH_" + df["creator_id"].astype(str)
        df["likes"] = pd.to_numeric(df["likes"], errors="coerce")
        df["comments"] = pd.to_numeric(df["comments"], errors="coerce")
        return df.sort_values("published_at").reset_index(drop=True)

    base = pd.Timestamp(start_date, tz="UTC")
    rows = []
    for c_idx in range(n_creators):
        cid = f"C{c_idx + 1:03d}"
        subs = 50_000 * (c_idx + 1)
        for p_idx in range(posts_per_creator):
            pub = base + pd.Timedelta(days=p_idx * freq_days + c_idx)
            is_short = (p_idx % 2 == 0)
            views = 10_000 * (c_idx + 1) + p_idx * 500
            title = f"Best sunscreen spf 50 skincare routine #{p_idx}" if p_idx % 3 == 0 else f"Daily glow makeup tutorial #{p_idx}"
            rows.append({
                "video_id": f"vid_{cid}_{p_idx:03d}",
                "channel_id": f"UC_SYNTH_{cid}",
                "creator_id": cid,
                "published_at": pub,
                "title": title,
                "title_l": title.lower(),
                "duration": "PT45S" if is_short else "PT8M0S",
                "views": float(views),
                "likes": float(views * 0.05),
                "comments": float(views * 0.005),
                "subscribers": float(subs),
                "fetched_at": "2026-12-28T00:00:00Z",
                "is_beauty": True,
                "seconds": 45 if is_short else 480,
                "is_short": is_short,
            })
    return pd.DataFrame(rows).sort_values("published_at").reset_index(drop=True)


def make_synthetic_candidates(rows: list[dict]) -> pd.DataFrame:
    """Build a deterministic candidate DataFrame suitable for resolver.resolve() and allocator.allocate()."""
    defaults = {
        "views_p10": 5_000.0,
        "views_p50": 15_000.0,
        "views_p90": 40_000.0,
        "subscribers": 100_000.0,
        "tier": "mid",
        "tier_match": True,
        "price": 10_000,
        "topic": "sunscreen & spf",
        "topic_label": "rising",
        "topic_growth": 0.25,
        "trend_boost": 1.12,
        "topic_lift": 1.0,
        "topic_posts": 10,
        "brand_fit": 0.80,
        "anomaly": False,
        "reasons": [],
        "content_tags": ["skincare"],
        "avoid_hits": 0,
        "topic_share": 0.5,
        "status": "ok",
        "status_reason": "",
        "activity_status": "active",
        "days_since_last_post": 5.0,
        "posts_last_30d": 6,
        "lifetime_uploads": 120,
        "source": "synthetic",
    }
    packed = []
    for r in rows:
        item = dict(defaults)
        item.update(r)
        packed.append(item)
    return pd.DataFrame(packed).set_index("creator_id")


@pytest.fixture
def sample_goal_spec() -> GoalSpec:
    return GoalSpec(
        product="sunscreen",
        audience="college students",
        topics=[
            Topic(name="sunscreen & spf", keywords=["sunscreen", "spf", "sun protection", "tan"]),
            Topic(name="skincare routine", keywords=["skincare", "skin care", "routine", "serum", "moisturi"]),
            Topic(name="oily & acne skin", keywords=["oily skin", "acne", "pimple", "glow"]),
        ],
        creator_type="micro",
        avoid=["bleach", "tanning"],
        budget_inr=1_000_000,
    )


@pytest.fixture
def mock_gemini_fact_grounded(monkeypatch: pytest.MonkeyPatch, sample_goal_spec: GoalSpec):
    """Patch Gemini calls deterministically with fact-grounded responses."""
    code_re = re.compile(r"\bc\s?-?(\d{1,3})\b", re.I)

    def _fake_json_call(prompt: str, schema, system: str, temperature: float = 0.2):
        if schema is GoalSpec:
            return sample_goal_spec.model_copy(deep=True, update={"budget_inr": None})
        if schema is PushIntent:
            low = prompt.lower()
            m = code_re.search(prompt)
            cid = f"C{int(m.group(1)):03d}" if m else None
            if any(w in low for w in ("approve", "looks good")):
                return PushIntent(intent="approve", creator_id=None)
            if "why not" in low:
                return PushIntent(intent="why_not", creator_id=cid)
            if any(w in low for w in ("target", "only micro", "only macro", "goal", "change topic")):
                return PushIntent(intent="change_goal", creator_id=None)
            if any(w in low for w in ("cut", "budget", "increase", "reduce")):
                return PushIntent(intent="change_budget", creator_id=None)
            if any(w in low for w in ("drop", "remove", "exclude", "without")):
                return PushIntent(intent="exclude", creator_id=cid)
            if any(w in low for w in ("add", "include", "force")):
                return PushIntent(intent="include", creator_id=cid)
            if low.strip().startswith("why"):
                return PushIntent(intent="why", creator_id=cid)
            return PushIntent(intent="question", creator_id=cid)
        raise ValueError(f"Unexpected schema in mock: {schema}")

    def _fake_text_call(prompt: str, system: str, temperature: float = 0.4) -> str:
        if "FACTS (JSON):" in prompt:
            raw = prompt.split("FACTS (JSON):", 1)[1].split("\n\nYour previous answer", 1)[0].strip()
            try:
                facts = json.loads(raw)
            except json.JSONDecodeError:
                facts = {}
        else:
            facts = {}
        if "budget_inr" in facts and "spent_inr" in facts:
            return f"Simulated plan uses {facts['spent_inr']} of {facts['budget_inr']}."
        if "new_plan" in facts:
            np_f = facts["new_plan"]
            return f"Plan updated. Simulated spend is {np_f['spent_inr']} of {np_f['budget_inr']}."
        if "asked_about" in facts:
            cid = facts["asked_about"].get("creator_id", "creator")
            return f"Reviewing {cid} based on simulated pricing and expected views."
        return "Summary based strictly on provided campaign facts."

    monkeypatch.setattr(llm, "json_call", _fake_json_call)
    monkeypatch.setattr(llm, "text_call", _fake_text_call)
    return {"json_call": _fake_json_call, "text_call": _fake_text_call}
