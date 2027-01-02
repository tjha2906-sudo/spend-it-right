"""Spend It Right — AI-Native Creator Campaign Co-Pilot (Streamlit Frontend).

Connects to the FastAPI backend (`uvicorn main:app --reload` at http://127.0.0.1:8000).
Run: python -m streamlit run ui/app.py
"""
import hashlib
import html
import json
import os
import sys
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def _sync_streamlit_secrets() -> None:
    try:
        for k in ("GEMINI_API_KEY", "GEMINI_MODEL", "API_URL", "EMBEDDED_BACKEND"):
            if k in st.secrets and not os.getenv(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass


_sync_streamlit_secrets()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
REPORT_PATH = ROOT_DIR / "models" / "proof_checks_report.json"

st.set_page_config(
    page_title="Spend It Right — Campaign Co-Pilot",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Royal Violet & Magenta SaaS Styling (#38065f, #941874, #711de0, #ffffff)
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    /* Global layout & layered gradient background */
    .stApp, [data-testid="stAppViewContainer"] {
        background:
            radial-gradient(900px circle at 10% 8%, rgba(113, 29, 224, 0.48), transparent 58%),
            radial-gradient(850px circle at 90% 14%, rgba(148, 24, 116, 0.50), transparent 56%),
            radial-gradient(780px circle at 50% 96%, rgba(148, 24, 116, 0.32), transparent 60%),
            linear-gradient(150deg, #38065f 0%, #2a0448 50%, #38065f 100%) !important;
        background-attachment: fixed !important;
        color: #ffffff;
    }
    #MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
    header[data-testid="stHeader"] { background: transparent !important; }
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 3rem;
        max-width: 1320px;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(56, 6, 95, 0.48);
        border-color: rgba(255, 255, 255, 0.18);
        border-radius: 14px;
    }

    /* Hero banner */
    .hero-card {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1.5rem;
        padding: 1.4rem 1.75rem;
        margin-bottom: 1.15rem;
        border-radius: 16px;
        border: 1px solid rgba(255, 255, 255, 0.24);
        background:
            radial-gradient(600px circle at 10% 10%, rgba(113, 29, 224, 0.42), transparent 60%),
            radial-gradient(500px circle at 92% 90%, rgba(148, 24, 116, 0.42), transparent 60%),
            linear-gradient(135deg, rgba(56, 6, 95, 0.94), rgba(148, 24, 116, 0.36));
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.32);
    }
    .hero-title {
        font-size: 1.95rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        margin: 0;
        color: #ffffff;
        line-height: 1.15;
    }
    .hero-accent {
        background: linear-gradient(90deg, #ffffff 10%, #f5d0fe 55%, #f9a8d4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: rgba(255, 255, 255, 0.84);
        font-size: 0.96rem;
        margin: 0.35rem 0 0 0;
        max-width: 720px;
        line-height: 1.45;
    }
    .status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        padding: 0.42rem 0.9rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        white-space: nowrap;
        border: 1px solid rgba(255, 255, 255, 0.24);
    }
    .status-online {
        background: rgba(16, 185, 129, 0.16);
        color: #34D399;
        border-color: rgba(16, 185, 129, 0.38);
    }
    .status-offline {
        background: rgba(244, 63, 94, 0.16);
        color: #FB7185;
        border-color: rgba(244, 63, 94, 0.38);
    }

    /* Elevated KPI cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(113, 29, 224, 0.28), rgba(56, 6, 95, 0.78));
        border: 1px solid rgba(255, 255, 255, 0.20);
        border-radius: 14px;
        padding: 1rem 1.15rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.24);
    }
    div[data-testid="stMetricLabel"] p {
        color: rgba(255, 255, 255, 0.78) !important;
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    div[data-testid="stMetricValue"] {
        color: #ffffff !important;
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.82rem !important;
        color: rgba(255, 255, 255, 0.78) !important;
        font-variant-numeric: tabular-nums;
    }
    div[data-testid="stMetricDelta"] svg {
        display: none;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        font-weight: 600;
        font-size: 0.94rem;
        padding: 0.55rem 0.9rem;
        color: rgba(255, 255, 255, 0.72);
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #ffffff;
    }
    div[data-baseweb="tab-highlight"] {
        background: linear-gradient(90deg, #ffffff, #941874) !important;
        height: 3px !important;
        border-radius: 3px;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        background: rgba(56, 6, 95, 0.62);
        border: 1px solid rgba(255, 255, 255, 0.26);
        color: #ffffff;
        transition: all 0.15s ease;
    }
    .stButton > button:hover {
        background: rgba(113, 29, 224, 0.42);
        border-color: rgba(255, 255, 255, 0.55);
        color: #ffffff;
    }
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #711de0, #941874);
        border: 1px solid rgba(255, 255, 255, 0.38);
        color: #ffffff;
        box-shadow: 0 4px 18px rgba(113, 29, 224, 0.38);
    }
    .stButton > button[kind="primary"]:hover {
        filter: brightness(1.08);
    }
    div[data-testid="stPopover"] > button {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.26);
        background: rgba(56, 6, 95, 0.62);
        color: #ffffff;
        transition: all 0.15s ease;
    }
    div[data-testid="stPopover"] > button:hover {
        border-color: rgba(255, 255, 255, 0.60);
        background: rgba(113, 29, 224, 0.42);
        color: #ffffff;
    }

    /* Cards & badges */
    .brief-box {
        background: linear-gradient(135deg, rgba(113, 29, 224, 0.24), rgba(56, 6, 95, 0.84));
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-left: 4px solid #ffffff;
        padding: 1.05rem 1.25rem;
        border-radius: 12px;
        margin: 0.65rem 0 1.05rem 0;
        line-height: 1.62;
        color: #ffffff;
    }
    .brief-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-bottom: 0.65rem;
    }
    .badge-ok, .badge-warn, .badge-info, .badge-approved {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.01em;
    }
    .badge-ok {
        background: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(16, 185, 129, 0.34);
    }
    .badge-warn {
        background: rgba(245, 158, 11, 0.18);
        color: #FBBF24;
        border: 1px solid rgba(245, 158, 11, 0.36);
    }
    .badge-info {
        background: rgba(113, 29, 224, 0.38);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.30);
    }
    .badge-approved {
        background: rgba(16, 185, 129, 0.22);
        color: #6EE7B7;
        border: 1px solid rgba(16, 185, 129, 0.45);
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        gap: 0.45rem;
        margin: 0.35rem 0 0.75rem 0;
    }
    .chip-tag {
        display: inline-block;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.78rem;
        background: rgba(56, 6, 95, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.22);
        color: rgba(255, 255, 255, 0.88);
    }
    .chip-tag b {
        color: #ffffff;
        font-weight: 600;
    }

    /* Utilization bar */
    .util-wrap {
        margin: 0.2rem 0 0.9rem 0;
    }
    .util-label {
        display: flex;
        justify-content: space-between;
        font-size: 0.78rem;
        color: rgba(255, 255, 255, 0.82);
        margin-bottom: 0.28rem;
    }
    .util-track {
        width: 100%;
        height: 7px;
        background: rgba(255, 255, 255, 0.18);
        border-radius: 999px;
        overflow: hidden;
    }
    .util-fill {
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, #711de0, #941874, #ffffff);
    }

    /* Trend cards */
    .trend-card {
        padding: 0.85rem 1rem;
        border-radius: 12px;
        background: rgba(56, 6, 95, 0.76);
        border: 1px solid rgba(255, 255, 255, 0.18);
        border-top: 3px solid #711de0;
        margin-bottom: 0.6rem;
    }
    .trend-rising { border-top-color: #10B981; }
    .trend-falling { border-top-color: #F43F5E; }
    .trend-flat { border-top-color: #711de0; }
    .trend-unknown { border-top-color: rgba(255, 255, 255, 0.45); }
    .trend-head {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.35rem;
    }
    .trend-name {
        font-size: 0.88rem;
        font-weight: 700;
        color: #ffffff;
    }
    .trend-pill {
        font-size: 0.7rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .pill-rising { background: rgba(16, 185, 129, 0.20); color: #34D399; }
    .pill-falling { background: rgba(244, 63, 94, 0.20); color: #FB7185; }
    .pill-flat { background: rgba(113, 29, 224, 0.35); color: #ffffff; }
    .pill-unknown { background: rgba(255, 255, 255, 0.16); color: rgba(255, 255, 255, 0.85); }
    .trend-val {
        font-size: 1.25rem;
        font-weight: 700;
        color: #ffffff;
        font-variant-numeric: tabular-nums;
    }
    .trend-sub {
        font-size: 0.77rem;
        color: rgba(255, 255, 255, 0.76);
        margin-top: 0.15rem;
    }

    /* Conflict cards */
    .conflict-box {
        background: rgba(148, 24, 116, 0.24);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-left: 4px solid #F59E0B;
        padding: 0.9rem 1.05rem;
        border-radius: 11px;
        margin-bottom: 0.65rem;
        font-size: 0.88rem;
        line-height: 1.5;
        color: #ffffff;
    }
    .conflict-rule {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 6px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.73rem;
        background: rgba(245, 158, 11, 0.20);
        color: #FCD34D;
        margin-left: 0.4rem;
    }

    /* Onboarding agent cards */
    .agent-card {
        background: linear-gradient(180deg, rgba(113, 29, 224, 0.24), rgba(56, 6, 95, 0.86));
        border: 1px solid rgba(255, 255, 255, 0.20);
        border-radius: 14px;
        padding: 1.1rem 1.2rem;
        height: 100%;
    }
    .agent-title {
        font-size: 1rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0.1rem 0 0.2rem 0;
    }
    .agent-tag {
        font-size: 0.73rem;
        font-weight: 600;
        color: #f5d0fe;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.5rem;
    }
    .agent-desc {
        font-size: 0.86rem;
        color: rgba(255, 255, 255, 0.84);
        line-height: 1.5;
        margin: 0;
    }

    /* Creator inspector card */
    .inspector-card {
        background: rgba(56, 6, 95, 0.72);
        border: 1px solid rgba(255, 255, 255, 0.20);
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        margin-bottom: 0.65rem;
        line-height: 1.65;
        font-size: 0.88rem;
        color: rgba(255, 255, 255, 0.84);
    }
    .inspector-card h5 {
        margin: 0 0 0.45rem 0;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #f5d0fe;
    }
    .inspector-card b {
        color: #ffffff;
    }

    .golden-bar {
        padding: 0.78rem 1.1rem;
        border-radius: 11px;
        background: rgba(148, 24, 116, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-left: 3px solid #ffffff;
        font-size: 0.85rem;
        color: rgba(255, 255, 255, 0.92);
        margin-top: 0.85rem;
    }
    .golden-bar b { color: #ffffff; }

    .section-kicker {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #f5d0fe;
        margin-bottom: 0.2rem;
    }
    .plan-title-row {
        display: flex;
        align-items: center;
        gap: 0.7rem;
        margin-bottom: 0.2rem;
    }
    .plan-title-row h3 {
        margin: 0;
        font-size: 1.38rem;
        font-weight: 700;
        color: #ffffff;
    }

    /* Interactive judge quick-start tour */
    .tour-card {
        background: linear-gradient(135deg, rgba(113, 29, 224, 0.24), rgba(56, 6, 95, 0.88));
        border: 1px solid rgba(255, 255, 255, 0.20);
        border-radius: 14px;
        padding: 1.15rem 1.35rem;
        margin: 0.65rem 0 0.85rem 0;
    }
    .tour-step-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        background: rgba(113, 29, 224, 0.38);
        color: #ffffff;
        border: 1px solid rgba(255, 255, 255, 0.30);
    }
    .tour-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0.55rem 0 0.4rem 0;
    }
    .tour-body {
        margin: 0.35rem 0 0.7rem 1.1rem;
        padding: 0;
        color: rgba(255, 255, 255, 0.84);
        font-size: 0.9rem;
        line-height: 1.6;
    }
    .tour-body b {
        color: #ffffff;
    }
    .tour-tip {
        background: rgba(148, 24, 116, 0.28);
        border: 1px solid rgba(255, 255, 255, 0.22);
        border-left: 3px solid #ffffff;
        border-radius: 8px;
        padding: 0.55rem 0.85rem;
        font-size: 0.84rem;
        color: rgba(255, 255, 255, 0.92);
    }
    .tour-tip b {
        color: #ffffff;
    }
    .tour-dots {
        color: rgba(255, 255, 255, 0.65);
        font-size: 0.8rem;
        margin-left: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def fmt_inr(val: float | int) -> str:
    if val is None or val != val:  # NaN / missing
        return "n/a"
    n = int(round(val))
    s = str(abs(n))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-₹" if n < 0 else "₹") + s


def _esc(val: object) -> str:
    return html.escape("" if val is None else str(val))


def _use_embedded_backend() -> bool:
    flag = os.getenv("EMBEDDED_BACKEND", "").strip().lower()
    if flag in ("1", "true", "yes"):
        return True
    if flag in ("0", "false", "no"):
        return False
    return bool(os.getenv("STREAMLIT_SHARING_MODE") or Path("/mount/src").exists())


def _embedded_client():
    from fastapi.testclient import TestClient
    import main as backend_main

    return TestClient(backend_main.app)


def backend_alive() -> bool:
    try:
        if _use_embedded_backend():
            return _embedded_client().get("/health").status_code == 200
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


def post_plan(goal_text: str, budget_inr: int | None = None) -> dict | None:
    payload = {"goal_text": goal_text}
    if budget_inr is not None:
        payload["budget_inr"] = int(budget_inr)
    try:
        if _use_embedded_backend():
            r = _embedded_client().post("/plan", json=payload)
        else:
            r = requests.post(f"{API_URL}/plan", json=payload, timeout=90)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Could not generate plan from backend ({API_URL}): {e}")
        return None


def post_chat(session_id: str, message: str) -> dict | None:
    try:
        if _use_embedded_backend():
            r = _embedded_client().post("/chat", json={"session_id": session_id, "message": message})
        else:
            r = requests.post(f"{API_URL}/chat", json={"session_id": session_id, "message": message}, timeout=90)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"Could not send follow-up to backend: {e}")
        return None


def get_creator_card(session_id: str, creator_id: str) -> dict | None:
    try:
        if _use_embedded_backend():
            r = _embedded_client().get(f"/creator/{session_id}/{creator_id}")
        else:
            r = requests.get(f"{API_URL}/creator/{session_id}/{creator_id}", timeout=15)
        r.raise_for_status()
        return r.json()
    except Exception:
        return None


def post_transcribe(audio_bytes: bytes, filename: str = "voice.wav", mime_type: str = "audio/wav") -> str | None:
    try:
        files = {"file": (filename, audio_bytes, mime_type)}
        if _use_embedded_backend():
            r = _embedded_client().post("/transcribe", files=files)
        else:
            r = requests.post(f"{API_URL}/transcribe", files=files, timeout=45)
        r.raise_for_status()
        return (r.json() or {}).get("text")
    except Exception as e:
        st.error(f"Could not transcribe audio: {e}")
        return None


def post_import_brief(file_bytes: bytes, filename: str) -> str | None:
    try:
        files = {"file": (filename, file_bytes, "application/octet-stream")}
        if _use_embedded_backend():
            r = _embedded_client().post("/import-brief", files=files)
        else:
            r = requests.post(f"{API_URL}/import-brief", files=files, timeout=45)
        if r.status_code == 422:
            try:
                detail = (r.json() or {}).get("detail")
            except Exception:
                detail = None
            st.session_state.goal_guidance = detail or "Uploaded file does not look like a valid beauty campaign brief."
            st.session_state.goal_guidance_kind = "warning"
            st.session_state.imported_source_note = ""
            st.session_state.plan = None
            st.session_state.needs_budget_goal = None
            return None
        r.raise_for_status()
        return (r.json() or {}).get("text")
    except Exception as e:
        st.error(f"Could not import brief file: {e}")
        return None


# Initialize session state
for key, default in [
    ("session_id", None),
    ("plan", None),
    ("explanation", ""),
    ("explanation_meta", {}),
    ("goal_parsed_by", ""),
    ("needs_budget_goal", None),
    ("chat_log", []),
    ("last_diff", None),
    ("goal_input", ""),
    ("goal_text_input", ""),
    ("pending_goal_text", None),
    ("pushback_input", ""),
    ("pending_pushback_text", None),
    ("voice_chat_note", ""),
    ("last_goal_audio_hash", None),
    ("last_brief_file_hash", None),
    ("last_chat_audio_hash", None),
    ("imported_source_note", ""),
    ("tour_step", 0),
    ("tour_shown", False),
    ("pending_demo_prompt", None),
    ("goal_guidance", ""),
    ("goal_guidance_kind", "info"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


def apply_plan_response(resp: dict, user_goal: str) -> None:
    if resp.get("needs_input"):
        if resp.get("missing") in ("goal", "domain"):
            st.session_state.needs_budget_goal = None
            st.session_state.goal_guidance = resp.get("question", "Please describe a beauty campaign goal and budget.")
            st.session_state.goal_guidance_kind = "warning" if resp.get("missing") == "domain" else "info"
            st.session_state.plan = None
            return
        st.session_state.goal_guidance = ""
        st.session_state.needs_budget_goal = user_goal
        st.session_state.plan = None
        return
    st.session_state.goal_guidance = ""
    st.session_state.needs_budget_goal = None
    st.session_state.session_id = resp["session_id"]
    st.session_state.plan = resp["plan"]
    st.session_state.explanation = resp.get("explanation", "")
    st.session_state.explanation_meta = resp.get("explanation_meta", {})
    st.session_state.goal_parsed_by = resp.get("goal_parsed_by", "")
    st.session_state.last_diff = None
    st.session_state.chat_log = []


def send_pushback(msg: str) -> None:
    sid = st.session_state.session_id
    if not sid or not msg.strip():
        return
    with st.spinner("Loading..."):
        res = post_chat(sid, msg.strip())
    if not res:
        return
    if res.get("plan"):
        st.session_state.plan = res["plan"]
    if res.get("diff"):
        st.session_state.last_diff = res["diff"]
        # A re-plan changes the plan, so the briefing box must describe the NEW plan, not the first one.
        if res.get("answer"):
            st.session_state.explanation = res["answer"]
    if res.get("explanation_meta"):
        st.session_state.explanation_meta = res["explanation_meta"]
    st.session_state.chat_log.append({
        "user": msg.strip(),
        "assistant": res.get("answer", ""),
        "intent": res.get("intent", ""),
        "meta": res.get("explanation_meta", {}),
        "diff": res.get("diff"),
    })


def _style_altair(chart):
    return (
        chart.configure(background="transparent")
        .configure_view(strokeWidth=0)
        .configure_axis(
            labelColor="#ffffff",
            titleColor="rgba(255,255,255,0.85)",
            gridColor="rgba(255,255,255,0.14)",
            domainColor="rgba(255,255,255,0.28)",
            tickColor="rgba(255,255,255,0.28)",
            labelFontSize=11,
            titleFontSize=11,
        )
        .configure_legend(
            labelColor="#ffffff",
            titleColor="rgba(255,255,255,0.85)",
            orient="bottom",
            direction="horizontal",
        )
    )


def _run_preset(prompt_text: str) -> None:
    st.session_state.goal_input = prompt_text
    st.session_state.pending_goal_text = prompt_text
    st.session_state.imported_source_note = ""
    st.session_state.goal_guidance = ""
    with st.spinner("Loading..."):
        res = post_plan(prompt_text)
    if res:
        apply_plan_response(res, prompt_text)
    st.rerun()


_DEMO_PROMPT = "We are launching a sunscreen for college students and we have ₹10 lakh."

TOUR_STEPS = [
    {
        "short": "1. Brief",
        "kicker": "Input · Text, Voice, or File",
        "title": "Describe your campaign in plain language",
        "bullets": [
            ("Type naturally: ", "English or Hinglish works — e.g. \"Sunscreen for college students, ₹10 lakh\"."),
            ("Voice & file buttons: ", "Use the inline mic button next to Build plan to speak your brief, or the paperclip button to import .txt, .md, .docx, or .pdf briefs."),
            ("Smart guardrails: ", "If you leave out the budget, the app asks once instead of guessing. If you leave out the product, it defaults honestly to general beauty."),
        ],
        "tip": "Try the Sunscreen launch (₹10L) preset or Vague goal (no budget) to see both paths.",
    },
    {
        "short": "2. ML & Guard",
        "kicker": "Engine · Zero Invented Numbers",
        "title": "Three specialist ML agents do all the math",
        "bullets": [
            ("Trend Scout: ", "Forecasts topic momentum using statsmodels Holt damped-trend smoothing blended with Dec 2026 posting velocity."),
            ("Influencer Intel: ", "Predicts next-post view ranges (p10 / p50 / p90) with a Direct + Residual LightGBM ensemble and Conformalized Quantile Regression."),
            ("Campaign Auditor: ", "Flags unusual patterns with IsolationForest, checks creator dormancy, and tags content niches with TF-IDF + Logistic Regression."),
            ("Privacy & honesty: ", "Creators are anonymized as C001–C166, prices are labeled SIMULATED (₹0.10/sub, min ₹5,000), and Number Guard verifies every digit Gemini writes."),
        ],
        "tip": "Watch the green Number Guard badge inside the Executive Briefing card after building a plan.",
    },
    {
        "short": "3. Pushback",
        "kicker": "Control · Challenge Every Pick",
        "title": "Question, tweak, and approve interactively",
        "bullets": [
            ("One-click or typed pushback: ", "Ask \"Why not the most followed?\", \"Cut budget by ₹2 lakh\", \"Drop C035\", or \"Only micro creators\" — or speak via the mic next to Send."),
            ("Deep inspection: ", "Switch to Creator Inspector for lifetime uploads and audience details, or Disagreements & Risks to see how agent conflicts were resolved."),
            ("Instant diffs: ", "Every budget or roster edit re-runs the allocator deterministically and highlights before/after deltas."),
        ],
        "tip": "Click \"Cut budget to ₹6,00,000\" to see top-ROI creators stay while repeat posts scale down.",
    },
    {
        "short": "4. Proof",
        "kicker": "Validation · Held-Out Future Posts",
        "title": "Audit accuracy, calibration, and honest misses",
        "bullets": [
            ("Zero-leakage time split: ", "Evaluated strictly on future posts with fetch-date fields (subscribers, lifetime uploads) excluded from all LightGBM features."),
            ("Beats both baselines: ", "Check LightGBM against Creator Recent Average and Gemini LLM guesses in the Model Proof & Honesty tab."),
            ("Calibrated & profitable: ", "Review 80% CQR interval coverage (~81.1%), realized views/₹1k lift vs. Most-Followed (+473.6% median), and the top-5 worst errors."),
        ],
        "tip": "Open the Model Proof & Honesty tab anytime to inspect charts and real failure cases.",
    },
]


def _render_tour_body(step_idx: int) -> None:
    idx = max(0, min(len(TOUR_STEPS) - 1, int(step_idx)))
    step = TOUR_STEPS[idx]
    bullets_html = "".join(
        f"<li><b>{_esc(head)}</b>{_esc(body)}</li>" for head, body in step["bullets"]
    )
    dots = " ".join("●" if i == idx else "○" for i in range(len(TOUR_STEPS)))
    st.markdown(
        f"""
        <div class='tour-card'>
          <div>
            <span class='tour-step-badge'>Step {idx + 1} of {len(TOUR_STEPS)} · {_esc(step['kicker'])}</span>
            <span class='tour-dots'>{dots}</span>
          </div>
          <div class='tour-title'>{_esc(step['title'])}</div>
          <ul class='tour-body'>{bullets_html}</ul>
          <div class='tour-tip'><b>Try this:</b> {_esc(step['tip'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.dialog("How to Use Spend It Right", width="large")
def _show_tour_dialog() -> None:
    step_idx = max(0, min(len(TOUR_STEPS) - 1, int(st.session_state.tour_step)))
    s_cols = st.columns(len(TOUR_STEPS), gap="small")
    for i, (col, step) in enumerate(zip(s_cols, TOUR_STEPS)):
        if col.button(
            step["short"],
            key=f"dlg_step_{i}",
            type="primary" if i == step_idx else "secondary",
            use_container_width=True,
        ):
            st.session_state.tour_step = i
            st.rerun(scope="fragment")

    _render_tour_body(st.session_state.tour_step)

    step_idx = int(st.session_state.tour_step)
    n1, n2, n3, n4 = st.columns([1.0, 1.0, 1.1, 1.6], gap="small")
    if n1.button("← Back", key="dlg_back", disabled=step_idx == 0, use_container_width=True):
        st.session_state.tour_step = step_idx - 1
        st.rerun(scope="fragment")
    if n2.button("Next →", key="dlg_next", disabled=step_idx == len(TOUR_STEPS) - 1, use_container_width=True):
        st.session_state.tour_step = step_idx + 1
        st.rerun(scope="fragment")
    if n3.button("Got it", key="dlg_close", use_container_width=True):
        st.rerun()
    if n4.button("Try ₹10L Demo", key="dlg_demo", type="primary", use_container_width=True):
        st.session_state.pending_demo_prompt = _DEMO_PROMPT
        st.rerun()


# ---------------------------------------------------------------------------
# Hero Header
# ---------------------------------------------------------------------------
is_online = backend_alive()
status_html = (
    "<span class='status-pill status-online'>● API Online · 166 Creators · LightGBM + CQR</span>"
    if is_online
    else "<span class='status-pill status-offline'>● API Offline</span>"
)
st.markdown(
    f"""
    <div class='hero-card'>
      <div>
        <h1 class='hero-title'>Spend It <span class='hero-accent'>Right</span></h1>
        <p class='hero-sub'>AI-native creator campaign co-pilot — describe your goal in plain words;
        three specialized ML agents pick who to back, allocate every rupee, and defend every tradeoff under a strict Number Guard.</p>
      </div>
      <div>{status_html}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not is_online:
    st.warning(
        f"Backend API not reachable at `{API_URL}`. Start it in a terminal first:\n\n"
        "```powershell\npython -m uvicorn main:app --reload\n```"
    )

_, tour_btn_col = st.columns([5.2, 1.6])
with tour_btn_col:
    open_tour_btn = st.button(
        "Quick Tour · How to Use",
        icon=":material/explore:",
        help="Open the 4-step interactive judge walkthrough",
        use_container_width=True,
    )

# Auto-open the walkthrough pop-up once per session on initial landing (never inline on the page).
if open_tour_btn:
    st.session_state.tour_step = 0
    st.session_state.tour_shown = True
    _show_tour_dialog()
elif (
    not st.session_state.tour_shown
    and not st.session_state.plan
    and not st.session_state.needs_budget_goal
):
    st.session_state.tour_shown = True
    _show_tour_dialog()

tab_copilot, tab_proof = st.tabs(["Campaign Co-Pilot", "Model Proof & Honesty"])

# ==============================================================================
# TAB 1: CAMPAIGN CO-PILOT
# ==============================================================================
with tab_copilot:
    if st.session_state.pending_demo_prompt:
        demo_prompt = st.session_state.pending_demo_prompt
        st.session_state.pending_demo_prompt = None
        _run_preset(demo_prompt)
    with st.container(border=True):
        st.markdown("<div class='section-kicker'>Step 1 · Campaign Brief</div>", unsafe_allow_html=True)
        if st.session_state.pending_goal_text is not None:
            st.session_state.goal_text_input = st.session_state.pending_goal_text
            st.session_state.goal_input = st.session_state.pending_goal_text
            st.session_state.pending_goal_text = None
        col_in, col_mic, col_file, col_btn = st.columns([5.2, 0.6, 0.6, 1.25], gap="small", vertical_alignment="center")
        with col_in:
            goal_text = st.text_input(
                "Campaign goal",
                placeholder="Example: We are launching a sunscreen for college students and we have ₹10 lakh.",
                key="goal_text_input",
                label_visibility="collapsed",
            )
        with col_mic:
            with st.popover("", icon=":material/mic:", help="Voice brief — speak your campaign goal and budget", use_container_width=True):
                st.markdown("**Voice brief**")
                st.caption("Speak your campaign goal and budget.")
                goal_audio = st.audio_input("Record campaign brief", key="goal_audio_input", label_visibility="collapsed")
        with col_file:
            with st.popover("", icon=":material/attach_file:", help="Import brief (.txt, .md, .docx, .pdf)", use_container_width=True):
                st.markdown("**Import campaign brief**")
                st.caption("Upload a `.txt`, `.md`, `.docx`, or `.pdf` file (up to 5 MB).")
                brief_file = st.file_uploader(
                    "Upload brief file",
                    type=["txt", "md", "docx", "pdf"],
                    key="brief_file_uploader",
                    label_visibility="collapsed",
                )
        with col_btn:
            run_btn = st.button("Build plan", type="primary", use_container_width=True)

        chosen_preset: str | None = None
        p_col1, p_col2, p_col3, _ = st.columns([1.8, 2.0, 1.8, 1.4])
        with p_col1:
            if st.button("Sunscreen launch (₹10L)", use_container_width=True):
                chosen_preset = "We are launching a sunscreen for college students and we have ₹10 lakh."
        with p_col2:
            if st.button("Micro-creator lip tint (₹5L)", use_container_width=True):
                chosen_preset = "We are promoting a budget matte lip tint with micro creators and have ₹5 lakh."
        with p_col3:
            if st.button("Vague goal (no budget)", use_container_width=True):
                chosen_preset = "We want to launch a lip balm for college students."
        if chosen_preset:
            _run_preset(chosen_preset)

        if goal_audio is not None:
            raw_audio = goal_audio.getvalue()
            audio_hash = hashlib.sha256(raw_audio).hexdigest() if raw_audio else None
            if raw_audio and audio_hash != st.session_state.last_goal_audio_hash:
                st.session_state.last_goal_audio_hash = audio_hash
                with st.spinner("Loading..."):
                    text = post_transcribe(
                        raw_audio,
                        getattr(goal_audio, "name", "voice.wav") or "voice.wav",
                        getattr(goal_audio, "type", "audio/wav") or "audio/wav",
                    )
                if text:
                    cleaned = " ".join(text.split())
                    st.session_state.pending_goal_text = cleaned
                    st.session_state.imported_source_note = "Transcribed from voice — review or edit above, then click Build plan."
                    st.rerun()

        if brief_file is not None:
            raw_file = brief_file.getvalue()
            file_hash = hashlib.sha256(raw_file).hexdigest() if raw_file else None
            if raw_file and file_hash != st.session_state.last_brief_file_hash:
                st.session_state.last_brief_file_hash = file_hash
                with st.spinner("Loading..."):
                    text = post_import_brief(raw_file, brief_file.name)
                if text:
                    cleaned = " ".join(text.split())[:2000]
                    st.session_state.goal_input = cleaned
                    st.session_state.pending_goal_text = cleaned
                    st.session_state.imported_source_note = (
                        f"Imported from {brief_file.name} ({len(text):,} chars) — review above and click Build plan."
                    )
                    st.session_state.goal_guidance = ""
                    st.rerun()
                elif st.session_state.goal_guidance:
                    st.rerun()

        if st.session_state.imported_source_note:
            st.caption(st.session_state.imported_source_note)

    if run_btn and goal_text.strip():
        st.session_state.goal_input = goal_text.strip()
        st.session_state.imported_source_note = ""
        st.session_state.goal_guidance = ""
        with st.spinner("Loading..."):
            res = post_plan(goal_text.strip())
        if res:
            apply_plan_response(res, goal_text.strip())
        st.rerun()

    if st.session_state.goal_guidance:
        if st.session_state.goal_guidance_kind == "warning":
            st.warning(st.session_state.goal_guidance)
        else:
            st.info(st.session_state.goal_guidance)

    # Inline single follow-up question when budget is missing
    if st.session_state.needs_budget_goal:
        with st.container(border=True):
            st.info("Before I build the plan, one quick question changes everything: **What budget should I plan with?**")
            b_col1, b_col2 = st.columns([2, 1])
            with b_col1:
                asked_budget = st.number_input("Budget in ₹", min_value=50_000, max_value=50_000_000, value=1_000_000, step=50_000)
            with b_col2:
                st.write("")
                if st.button("Create plan with this budget", type="primary", use_container_width=True):
                    with st.spinner("Loading..."):
                        res = post_plan(st.session_state.needs_budget_goal, int(asked_budget))
                    if res:
                        apply_plan_response(res, st.session_state.needs_budget_goal)
                    st.rerun()

    p = st.session_state.plan

    # Onboarding architecture cards before first plan
    if not p and not st.session_state.needs_budget_goal:
        st.write("")
        a1, a2, a3 = st.columns(3)
        with a1:
            st.markdown(
                """
                <div class='agent-card'>
                  <div class='agent-tag'>Agent 1 · Forecasting</div>
                  <div class='agent-title'>Trend Scout</div>
                  <p class='agent-desc'>Runs damped-trend Holt smoothing (statsmodels) on 24 months of normalized attention share, blended with Dec 2026 posting-volume momentum.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a2:
            st.markdown(
                """
                <div class='agent-card'>
                  <div class='agent-tag'>Agent 2 · Quantile ML</div>
                  <div class='agent-title'>Influencer Intel</div>
                  <p class='agent-desc'>Predicts next-post view ranges (p10 / p50 / p90) with a Direct + Residual LightGBM ensemble, 38 causal features, and Conformalized Quantile Regression.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with a3:
            st.markdown(
                """
                <div class='agent-card'>
                  <div class='agent-tag'>Agent 3 · Risk & Fit</div>
                  <div class='agent-title'>Campaign Auditor</div>
                  <p class='agent-desc'>Flags unusual engagement patterns with IsolationForest, checks creator dormancy, and tags content niches using TF-IDF + Logistic Regression.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.markdown(
            "<div class='golden-bar'><b>Golden Rule:</b> Every number comes from our trained ML models, public YouTube data, "
            "or you. Gemini handles <b>words only</b> — verified by a unit-aware <b>Number Guard</b>.</div>",
            unsafe_allow_html=True,
        )

    if p:
        st.write("")
        tot = p.get("totals", {}) or {}
        budget_inr = p.get("budget_inr", 0) or 0
        spent_inr = p.get("spent_inr", 0) or 0
        left_inr = p.get("left_inr", 0) or 0
        approved_badge = (
            "<span class='badge-approved'>APPROVED</span>"
            if p.get("approved")
            else "<span class='badge-info'>DRAFT PLAN</span>"
        )
        st.markdown(
            f"<div class='section-kicker'>Step 2 · Allocation Output</div>"
            f"<div class='plan-title-row'><h3>Recommended Spending Plan</h3>{approved_badge}</div>",
            unsafe_allow_html=True,
        )

        # Parsed goal metadata chips
        goal_obj = p.get("goal") or {}
        chips = []
        if goal_obj.get("product"):
            chips.append(f"<span class='chip-tag'><b>Product:</b> {_esc(goal_obj['product'])}</span>")
        if goal_obj.get("audience"):
            chips.append(f"<span class='chip-tag'><b>Audience:</b> {_esc(goal_obj['audience'])}</span>")
        if goal_obj.get("creator_type"):
            chips.append(f"<span class='chip-tag'><b>Tier target:</b> {_esc(goal_obj['creator_type'])}</span>")
        if p.get("as_of_date"):
            chips.append(f"<span class='chip-tag'><b>As of:</b> {_esc(p['as_of_date'])}</span>")
        mc = p.get("manager_changes") or {}
        if mc.get("include"):
            chips.append(f"<span class='chip-tag'><b>Forced in:</b> {_esc(', '.join(mc['include']))}</span>")
        if mc.get("exclude"):
            chips.append(f"<span class='chip-tag'><b>Excluded:</b> {_esc(', '.join(mc['exclude']))}</span>")
        if chips:
            st.markdown(f"<div class='chip-row'>{''.join(chips)}</div>", unsafe_allow_html=True)

        # Budget utilization bar
        util_pct = (spent_inr / budget_inr * 100.0) if budget_inr > 0 else 0.0
        util_clamped = max(0.0, min(100.0, util_pct))
        st.markdown(
            f"""
            <div class='util-wrap'>
              <div class='util-label'>
                <span>Budget utilization: <b style='color:#F1F5F9'>{util_pct:.1f}%</b></span>
                <span>{fmt_inr(spent_inr)} allocated · {fmt_inr(left_inr)} unspent</span>
              </div>
              <div class='util-track'><div class='util-fill' style='width:{util_clamped:.1f}%'></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # KPI cards (keep delta_color="off" so no misleading green up arrows appear)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Budget", fmt_inr(budget_inr), f"Left: {fmt_inr(left_inr)}", delta_color="off")
        k2.metric(
            "Spent (Simulated)",
            fmt_inr(spent_inr),
            f"₹{tot.get('inr_per_1000_views_likely', 0.0)} / 1k views",
            delta_color="off",
        )
        k3.metric(
            "Creators & Posts",
            f"{tot.get('creators', 0)} creators",
            f"{tot.get('posts', 0)} posts total",
            delta_color="off",
        )
        k4.metric(
            "Likely Views",
            f"{tot.get('expected_views_likely', 0):,}",
            f"80% range: {tot.get('expected_views_low', 0):,} – {tot.get('expected_views_high', 0):,}",
            delta_color="off",
        )

        # Before/After diff banner if a replan happened
        d = st.session_state.last_diff
        if d:
            st.success(
                f"**Plan updated** — Budget: {fmt_inr(d['budget_before_inr'])} → {fmt_inr(d['budget_after_inr'])} | "
                f"Likely views: {d['likely_views_before']:,} → {d['likely_views_after']:,} | "
                f"{len(d['changes'])} creator(s) changed."
            )

        # Briefing + number guard badge
        meta = st.session_state.explanation_meta or {}
        nc = meta.get("number_check", "")
        src = meta.get("source", "")
        badge = (
            f"<span class='badge-ok'>Number Guard: passed ({_esc(src)})</span>"
            if nc == "passed"
            else f"<span class='badge-warn'>Number Guard: {_esc(nc or 'template fallback')}</span>"
        )
        goal_badge = f"<span class='badge-info'>Goal parser: {_esc(st.session_state.goal_parsed_by or 'gemini')}</span>"
        explanation_html = _esc(st.session_state.explanation).replace("\n", "<br/>")
        st.markdown(
            f"<div class='brief-box'><div class='brief-meta'>{goal_badge}{badge}</div>{explanation_html}</div>",
            unsafe_allow_html=True,
        )

        # Trends strip
        trends = p.get("trends") or []
        if trends:
            t_cols = st.columns(len(trends))
            for col, tr in zip(t_cols, trends):
                lbl_raw = str(tr.get("label", "unknown")).lower()
                css_cls = lbl_raw if lbl_raw in ("rising", "falling", "flat", "unknown") else "unknown"
                g_txt = f"{tr['growth']:+.0%}" if tr.get("growth") is not None else "n/a"
                dec_txt = (
                    f"Dec: {tr.get('dec_posts', 0)} posts ({tr['dec_volume_growth']:+.0%})"
                    if tr.get("dec_volume_growth") is not None
                    else f"{tr.get('recent_posts', 0)} recent posts (90d)"
                )
                col.markdown(
                    f"""
                    <div class='trend-card trend-{css_cls}'>
                      <div class='trend-head'>
                        <span class='trend-name'>{_esc(str(tr.get('topic', '')).title())}</span>
                        <span class='trend-pill pill-{css_cls}'>{_esc(lbl_raw)}</span>
                      </div>
                      <div class='trend-val'>{_esc(g_txt)}</div>
                      <div class='trend-sub'>{_esc(dec_txt)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        # Two-column Co-Pilot workspace
        col_main, col_chat = st.columns([1.68, 1.0], gap="large")

        with col_main:
            sub_alloc, sub_inspect, sub_risk = st.tabs(
                ["Allocation & Charts", "Creator Inspector", "Disagreements & Risks"]
            )

            with sub_alloc:
                lines = p.get("lines") or []
                df_lines = pd.DataFrame(lines)
                if not df_lines.empty:
                    display_df = pd.DataFrame({
                        "Creator": df_lines["creator_id"],
                        "Tier": df_lines["tier"].str.title() if "tier" in df_lines.columns else "",
                        "Subs": df_lines["subscribers"] if "subscribers" in df_lines.columns else 0,
                        "Posts": df_lines["posts"],
                        "Spend (₹)": df_lines["spend_inr"],
                        "Likely (p50)": df_lines["expected_views_likely"],
                        "Low (p10)": df_lines["expected_views_low"],
                        "High (p90)": df_lines["expected_views_high"],
                        "Topic": df_lines["topic"].astype(str).str.title() if "topic" in df_lines.columns else "",
                        "Fit": df_lines["brand_fit"].astype(float) if "brand_fit" in df_lines.columns else 0.0,
                        "Status": df_lines["status"].map({"ok": "OK", "cautious": "Cautious"}).fillna(df_lines["status"]),
                        "Activity": (
                            df_lines["activity_status"].astype(str).str.title()
                            if "activity_status" in df_lines.columns
                            else "Active"
                        ),
                    })
                    st.dataframe(
                        display_df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Subs": st.column_config.NumberColumn("Subs", format="localized"),
                            "Posts": st.column_config.NumberColumn("Posts", format="%d"),
                            "Spend (₹)": st.column_config.NumberColumn("Spend (₹)", format="₹%d"),
                            "Likely (p50)": st.column_config.NumberColumn("Likely (p50)", format="localized"),
                            "Low (p10)": st.column_config.NumberColumn("Low (p10)", format="localized"),
                            "High (p90)": st.column_config.NumberColumn("High (p90)", format="localized"),
                            "Fit": st.column_config.ProgressColumn("Fit", min_value=0.0, max_value=1.0, format="%.2f"),
                        },
                    )

                    import altair as alt

                    def _fmt_compact_views(n: float | int) -> str:
                        val = float(n or 0)
                        if val >= 1_000_000:
                            return f"{val / 1_000_000:.1f}M"
                        if val >= 1_000:
                            return f"{val / 1_000:.0f}k"
                        return f"{int(round(val))}"

                    top_df = df_lines.head(10).copy()
                    top_df["audit_label"] = top_df["status"].map({"ok": "OK", "cautious": "Cautious"}).fillna(top_df["status"])
                    top_df["spend_lbl"] = top_df["spend_inr"].apply(fmt_inr)
                    top_df["p50_lbl"] = "Likely: " + top_df["expected_views_likely"].apply(_fmt_compact_views)
                    spend_max = max(float(top_df["spend_inr"].max()), 1.0) * 1.18
                    views_max = max(float(top_df["expected_views_high"].max()), 1.0) * 1.24
                    views_order = alt.EncodingSortField("expected_views_likely", order="descending")

                    with st.container(border=True):
                        st.markdown("**Simulated Spend by Creator (Top 10)**")
                        spend_bars = (
                            alt.Chart(top_df)
                            .mark_bar(cornerRadiusEnd=5)
                            .encode(
                                y=alt.Y(
                                    "creator_id:N",
                                    sort="-x",
                                    title=None,
                                    scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22),
                                    axis=alt.Axis(labelOverlap=False, labelPadding=10, title=None),
                                ),
                                x=alt.X(
                                    "spend_inr:Q",
                                    title="Spend (₹, simulated)",
                                    scale=alt.Scale(domain=[0, spend_max]),
                                    axis=alt.Axis(format="~s"),
                                ),
                                color=alt.Color(
                                    "audit_label:N",
                                    legend=alt.Legend(title=None, orient="top"),
                                    scale=alt.Scale(domain=["OK", "Cautious"], range=["#711de0", "#941874"]),
                                ),
                                tooltip=[
                                    alt.Tooltip("creator_id:N", title="Creator"),
                                    alt.Tooltip("posts:Q", title="Posts"),
                                    alt.Tooltip("spend_inr:Q", title="Spend (₹)", format=","),
                                    alt.Tooltip("audit_label:N", title="Status"),
                                ],
                            )
                        )
                        spend_labels = (
                            alt.Chart(top_df)
                            .mark_text(align="left", baseline="middle", dx=6, color="#ffffff", fontSize=11)
                            .encode(
                                y=alt.Y(
                                    "creator_id:N",
                                    sort=alt.EncodingSortField("spend_inr", order="descending"),
                                    title=None,
                                    scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22),
                                ),
                                x=alt.X("spend_inr:Q", scale=alt.Scale(domain=[0, spend_max])),
                                text="spend_lbl:N",
                            )
                        )
                        spend_chart = (spend_bars + spend_labels).properties(height=alt.Step(32))
                        st.altair_chart(_style_altair(spend_chart), use_container_width=True)

                    with st.container(border=True):
                        st.markdown("**Predicted Views & 80% Range (p10–p90)**")
                        st.caption("Light bar shows the cautious 80% range (p10 to p90); white dot marks likely views (p50).")
                        range_rule = (
                            alt.Chart(top_df)
                            .mark_rule(color="rgba(255,255,255,0.45)", strokeWidth=4, strokeCap="round")
                            .encode(
                                y=alt.Y(
                                    "creator_id:N",
                                    sort=views_order,
                                    title=None,
                                    scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22),
                                    axis=alt.Axis(labelOverlap=False, labelPadding=10, title=None),
                                ),
                                x=alt.X(
                                    "expected_views_low:Q",
                                    title="Predicted Views",
                                    scale=alt.Scale(domain=[0, views_max]),
                                    axis=alt.Axis(format="~s"),
                                ),
                                x2="expected_views_high:Q",
                                tooltip=[
                                    alt.Tooltip("creator_id:N", title="Creator"),
                                    alt.Tooltip("expected_views_low:Q", title="Low (p10)", format=","),
                                    alt.Tooltip("expected_views_likely:Q", title="Likely (p50)", format=","),
                                    alt.Tooltip("expected_views_high:Q", title="High (p90)", format=","),
                                ],
                            )
                        )
                        p10_pts = (
                            alt.Chart(top_df)
                            .mark_circle(size=35, color="#d8b4fe")
                            .encode(
                                y=alt.Y("creator_id:N", sort=views_order, scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22)),
                                x=alt.X("expected_views_low:Q", scale=alt.Scale(domain=[0, views_max])),
                            )
                        )
                        p90_pts = (
                            alt.Chart(top_df)
                            .mark_circle(size=35, color="#f5d0fe")
                            .encode(
                                y=alt.Y("creator_id:N", sort=views_order, scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22)),
                                x=alt.X("expected_views_high:Q", scale=alt.Scale(domain=[0, views_max])),
                            )
                        )
                        p50_pts = (
                            alt.Chart(top_df)
                            .mark_circle(size=110, color="#ffffff", stroke="#711de0", strokeWidth=1.5)
                            .encode(
                                y=alt.Y("creator_id:N", sort=views_order, scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22)),
                                x=alt.X("expected_views_likely:Q", scale=alt.Scale(domain=[0, views_max])),
                                tooltip=[
                                    alt.Tooltip("creator_id:N", title="Creator"),
                                    alt.Tooltip("expected_views_low:Q", title="Low (p10)", format=","),
                                    alt.Tooltip("expected_views_likely:Q", title="Likely (p50)", format=","),
                                    alt.Tooltip("expected_views_high:Q", title="High (p90)", format=","),
                                ],
                            )
                        )
                        p50_labels = (
                            alt.Chart(top_df)
                            .mark_text(align="left", baseline="middle", dx=8, color="#ffffff", fontSize=11)
                            .encode(
                                y=alt.Y("creator_id:N", sort=views_order, scale=alt.Scale(paddingInner=0.38, paddingOuter=0.22)),
                                x=alt.X("expected_views_high:Q", scale=alt.Scale(domain=[0, views_max])),
                                text="p50_lbl:N",
                            )
                        )
                        views_chart = (range_rule + p10_pts + p90_pts + p50_pts + p50_labels).properties(height=alt.Step(32))
                        st.altair_chart(_style_altair(views_chart), use_container_width=True)
                else:
                    st.info("No creators fit the current budget and constraints. Try increasing the budget or adjusting your goal.")

            with sub_inspect:
                options = [l["creator_id"] for l in (p.get("lines") or [])]
                options += [g["creator_id"] for g in (p.get("given_up") or [])]
                if p.get("biggest_creator_not_picked"):
                    options.append(p["biggest_creator_not_picked"][0]["creator_id"])
                options = list(dict.fromkeys(options))
                if not options:
                    st.info("No creators available to inspect for this plan.")
                else:
                    pick = st.selectbox("Choose anonymized creator code", options)
                    if pick and st.session_state.session_id:
                        card = get_creator_card(st.session_state.session_id, pick)
                        if card:
                            act_st = card.get("activity_status", "active")
                            days_ago = card.get("days_since_last_post")
                            p30 = card.get("posts_last_30d", 0)
                            up_tot = card.get("lifetime_uploads")
                            days_label = f"{int(round(days_ago))}d ago" if days_ago is not None else "n/a"
                            up_label = f"{up_tot:,}" if up_tot is not None else "n/a"
                            tag_pills = "".join(
                                f"<span class='chip-tag'>{_esc(t)}</span>" for t in (card.get("content_tags") or [])
                            ) or "<span class='chip-tag'>—</span>"

                            cc1, cc2, cc3 = st.columns(3)
                            with cc1:
                                st.markdown(
                                    f"""
                                    <div class='inspector-card'>
                                      <h5>Audience & Pricing</h5>
                                      <b>Tier:</b> {_esc(str(card['tier']).title())}<br/>
                                      <b>Subscribers:</b> {card['subscribers']:,}<br/>
                                      <b>Sim. price/post:</b> {fmt_inr(card['price_per_post_inr_simulated'])}<br/>
                                      <b>Value rank:</b> {_esc(card['value_rank'] or 'excluded')}<br/>
                                      <b>Lifetime uploads:</b> {up_label}
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            with cc2:
                                st.markdown(
                                    f"""
                                    <div class='inspector-card'>
                                      <h5>Prediction & Topic</h5>
                                      <b>Likely (p50):</b> {card['views_likely']:,}<br/>
                                      <b>80% range:</b> {card['views_low']:,}–{card['views_high']:,}<br/>
                                      <b>Topic:</b> {_esc(card['topic'])} ({_esc(card['topic_trend'])})<br/>
                                      <b>On-topic posts:</b> {card['topic_posts']} · lift {card['topic_lift']}x<br/>
                                      <b>Activity:</b> {_esc(act_st)} ({days_label}, {p30}/30d)
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            with cc3:
                                st.markdown(
                                    f"""
                                    <div class='inspector-card'>
                                      <h5>Brand Fit & Audit</h5>
                                      <b>Brand fit:</b> {card['brand_fit']:.2f}<br/>
                                      <b>Status:</b> {_esc(card['status'])}<br/>
                                      <b>Note:</b> {_esc(card['why_not'] or 'picked in plan')}<br/>
                                      <div class='chip-row' style='margin-top:0.45rem'>{tag_pills}</div>
                                    </div>
                                    """,
                                    unsafe_allow_html=True,
                                )
                            if card.get("auditor_flags"):
                                st.caption("Auditor notes (check before paying): " + "; ".join(card["auditor_flags"]))

            with sub_risk:
                conflicts = p.get("conflicts") or []
                if conflicts:
                    st.markdown("**Agent Disagreements & Resolutions**")
                    st.caption("Flags mean **worth checking before paying**, never an accusation.")
                    for c in conflicts:
                        st.markdown(
                            f"<div class='conflict-box'>"
                            f"<b>{_esc(c['creator_id'])}</b><span class='conflict-rule'>{_esc(c['rule'])}</span><br/>"
                            f"• <b>Trend Scout:</b> {_esc(c['trend_scout'])}<br/>"
                            f"• <b>Influencer Intel:</b> {_esc(c['influencer_intel'])}<br/>"
                            f"• <b>Campaign Auditor:</b> {_esc(c['campaign_auditor'])}<br/>"
                            f"• <b>Decision:</b> {_esc(c['decision'])}"
                            f"</div>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.info("No agent disagreements were triggered for this plan.")

                tc1, tc2 = st.columns(2)
                with tc1:
                    st.markdown("**Passed on (next-best options)**")
                    given_up = p.get("given_up") or []
                    for g in given_up:
                        st.write(f"- **{g['creator_id']}** ({g['value_per_1000_inr']} views/₹1k): {g['why_not']}")
                    if p.get("biggest_creator_not_picked"):
                        b = p["biggest_creator_not_picked"][0]
                        st.write(f"- Biggest skipped: **{b['creator_id']}** ({b['subscribers']:,} subs) — {b['why_not']}")
                    if not given_up and not p.get("biggest_creator_not_picked"):
                        st.caption("None.")
                with tc2:
                    st.markdown("**Risks & uncertainty**")
                    risks = p.get("risks") or []
                    for r in risks:
                        st.write(f"- {r}")
                    if not risks:
                        st.caption("No extra risks flagged.")

        with col_chat:
            with st.container(border=True):
                st.markdown("<div class='section-kicker'>Step 3 · Interactive Control</div>", unsafe_allow_html=True)
                st.markdown("#### Co-Pilot Pushback")
                st.caption("Question picks, adjust budget, drop/add creators, or approve.")

                top_creator = p["lines"][0]["creator_id"] if (p.get("lines")) else "C014"
                qa1, qa2 = st.columns(2)
                if qa1.button("Why not the most followed?", use_container_width=True):
                    send_pushback("Why not the most followed creator?")
                    st.rerun()
                if qa2.button("Cut budget to ₹6,00,000", use_container_width=True):
                    send_pushback("Cut the budget to ₹6,00,000")
                    st.rerun()

                qa3, qa4 = st.columns(2)
                if qa3.button(f"Drop {top_creator}", use_container_width=True):
                    send_pushback(f"Drop {top_creator}")
                    st.rerun()
                if qa4.button("Approve this plan", type="primary", use_container_width=True):
                    send_pushback("Approve the plan")
                    st.rerun()

                if st.session_state.pending_pushback_text is not None:
                    st.session_state.pushback_input = st.session_state.pending_pushback_text
                    st.session_state.pending_pushback_text = None

                chat_in, chat_mic, chat_send = st.columns([3.45, 0.72, 1.15], gap="small", vertical_alignment="center")
                with chat_in:
                    user_msg = st.text_input(
                        "Ask a question or push back",
                        placeholder="e.g., Why not C072? / Increase budget to ₹12 lakh",
                        label_visibility="collapsed",
                        key="pushback_input",
                    )
                with chat_mic:
                    with st.popover("", icon=":material/mic:", help="Speak a follow-up", use_container_width=True):
                        st.markdown("**Voice pushback**")
                        st.caption("Speak a question, budget change, or creator edit.")
                        chat_audio = st.audio_input("Speak a follow-up", key="chat_audio_input", label_visibility="collapsed")
                with chat_send:
                    send_btn = st.button("Send", use_container_width=True)

                if send_btn and user_msg.strip():
                    send_pushback(user_msg.strip())
                    st.session_state.pending_pushback_text = ""
                    st.session_state.voice_chat_note = ""
                    st.rerun()

                if chat_audio is not None:
                    raw_chat_audio = chat_audio.getvalue()
                    chat_hash = hashlib.sha256(raw_chat_audio).hexdigest() if raw_chat_audio else None
                    if raw_chat_audio and chat_hash != st.session_state.last_chat_audio_hash:
                        st.session_state.last_chat_audio_hash = chat_hash
                        with st.spinner("Loading..."):
                            transcript = post_transcribe(
                                raw_chat_audio,
                                getattr(chat_audio, "name", "pushback.wav") or "pushback.wav",
                                getattr(chat_audio, "type", "audio/wav") or "audio/wav",
                            )
                        if transcript:
                            cleaned = " ".join(transcript.split())
                            st.session_state.pending_pushback_text = cleaned
                            st.session_state.voice_chat_note = "Transcribed from voice — review or edit above, then click Send."
                            st.rerun()

                if st.session_state.voice_chat_note:
                    st.caption(st.session_state.voice_chat_note)

                if st.session_state.chat_log:
                    st.divider()
                    for turn in reversed(st.session_state.chat_log):
                        with st.chat_message("user"):
                            st.markdown(turn["user"])
                        with st.chat_message("assistant"):
                            st.markdown(turn["assistant"])
                            t_meta = turn.get("meta") or {}
                            if t_meta:
                                st.caption(
                                    f"intent={turn['intent']} · source={t_meta.get('source')} · "
                                    f"number_check={t_meta.get('number_check')}"
                                )
                else:
                    st.caption("Try asking: *“Why not C048?”*, *“Cut budget by ₹2 lakh”*, or *“Only micro creators”*.")

        # Transparency Footer
        st.divider()
        lbl = p.get("labels") or {}
        st.caption(
            f"**Transparency:** {lbl.get('prices', '')} | **Predictions:** {lbl.get('predictions', '')} | "
            f"**Data:** {lbl.get('data', '')}"
        )


# ==============================================================================
# TAB 2: MODEL PROOF & HONESTY
# ==============================================================================
with tab_proof:
    st.markdown("<div class='section-kicker'>Validation · Zero Leakage</div>", unsafe_allow_html=True)
    st.subheader("Proof Checks on Held-Out Future Posts")
    if not REPORT_PATH.exists():
        st.info("Run `python -m models.train_influencer_intel` and `python -m models.evaluate_proof_checks` to generate proof checks.")
    else:
        rep = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        sp = rep["split"]
        b_all = rep["proof_check_2_baselines"]["all_test_lightgbm_vs_recent_avg"]
        pc3 = rep["proof_check_3_calibration_80pct"]
        pc4 = rep["proof_check_4_plan_vs_most_followed"]

        # Headline Proof KPIs
        pk1, pk2, pk3, pk4 = st.columns(4)
        pk1.metric("Held-Out Test Posts", f"{sp['test_n']:,}", f"Cutoff: {sp['cutoff_date']}", delta_color="off")
        pk2.metric(
            "LightGBM Spearman",
            f"{b_all['lightgbm']['spearman']:.4f}",
            f"vs {b_all['recent_average']['spearman']:.4f} recent avg",
            delta_color="off",
        )
        pk3.metric(
            "CQR 80% Coverage",
            f"{pc3['overall']['calibrated_coverage']:.1%}",
            f"Raw was {pc3['overall']['raw_coverage']:.1%}",
            delta_color="off",
        )
        pk4.metric(
            "Median Plan Lift",
            f"{pc4['views_per_1000_inr_lift_median_pct']:+.1f}%",
            f"Mean lift: {pc4['views_per_1000_inr_lift_mean_pct']:+.1f}%",
            delta_color="off",
        )

        st.warning(f"**Data disclosure:** {sp['leakage_disclosure']}")

        # Visual Proof Charts
        import altair as alt

        vc1, vc2 = st.columns(2, gap="large")
        with vc1:
            st.markdown("#### 80% Confidence Interval Calibration")
            cal_chart_rows = []
            for seg in ("overall", "shorts", "long_form"):
                seg_name = seg.replace("_", " ").title()
                cal_chart_rows.append({"Segment": seg_name, "Interval": "Raw", "Coverage": pc3[seg]["raw_coverage"]})
                cal_chart_rows.append({"Segment": seg_name, "Interval": "CQR Calibrated", "Coverage": pc3[seg]["calibrated_coverage"]})
            cal_chart_df = pd.DataFrame(cal_chart_rows)
            bars = (
                alt.Chart(cal_chart_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Segment:N", title=None),
                    xOffset="Interval:N",
                    y=alt.Y("Coverage:Q", title="Actual Coverage", scale=alt.Scale(domain=[0, 1.0]), axis=alt.Axis(format="%")),
                    color=alt.Color(
                        "Interval:N",
                        title=None,
                        scale=alt.Scale(domain=["Raw", "CQR Calibrated"], range=["#941874", "#711de0"]),
                    ),
                    tooltip=[
                        alt.Tooltip("Segment:N"),
                        alt.Tooltip("Interval:N"),
                        alt.Tooltip("Coverage:Q", format=".1%"),
                    ],
                )
            )
            target_line = (
                alt.Chart(pd.DataFrame({"y": [0.80]}))
                .mark_rule(color="#ffffff", strokeDash=[5, 4], strokeWidth=2)
                .encode(y="y:Q")
            )
            st.altair_chart(_style_altair((bars + target_line).properties(height=270)), use_container_width=True)
            st.caption(f"Dashed line = 80% target. CQR shift learned strictly on `val_cal`: `{pc3['cqr_cal_delta_log']:+.4f}` in log1p(views).")

        with vc2:
            st.markdown("#### Realized Views / ₹1k vs Most-Followed")
            ours, base = pc4["our_plan"], pc4["most_followed_baseline"]
            lift_df = pd.DataFrame([
                {"Metric": "Median Views / ₹1k", "Strategy": "Our Trained Planner", "ViewsPer1k": ours["realized_median_views_per_1000_inr"]},
                {"Metric": "Median Views / ₹1k", "Strategy": "Most-Followed Baseline", "ViewsPer1k": base["realized_median_views_per_1000_inr"]},
                {"Metric": "Mean Views / ₹1k", "Strategy": "Our Trained Planner", "ViewsPer1k": ours["realized_mean_views_per_1000_inr"]},
                {"Metric": "Mean Views / ₹1k", "Strategy": "Most-Followed Baseline", "ViewsPer1k": base["realized_mean_views_per_1000_inr"]},
            ])
            lift_chart = (
                alt.Chart(lift_df)
                .mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5)
                .encode(
                    x=alt.X("Metric:N", title=None),
                    xOffset="Strategy:N",
                    y=alt.Y("ViewsPer1k:Q", title="Realized Views per ₹1,000", axis=alt.Axis(format="~s")),
                    color=alt.Color(
                        "Strategy:N",
                        title=None,
                        scale=alt.Scale(domain=["Our Trained Planner", "Most-Followed Baseline"], range=["#711de0", "#941874"]),
                    ),
                    tooltip=[
                        alt.Tooltip("Metric:N"),
                        alt.Tooltip("Strategy:N"),
                        alt.Tooltip("ViewsPer1k:Q", title="Views / ₹1k", format=",.1f"),
                    ],
                )
                .properties(height=270)
            )
            st.altair_chart(_style_altair(lift_chart), use_container_width=True)
            st.caption(f"Evaluated on {pc4['common_creators']} creators with history before and real posts after cutoff. {pc4['price_label']}.")

        # Check 1 & 2 Table
        st.markdown("#### 1 & 2. Time-Split Accuracy vs Baselines")
        rows = [
            {"Model": "LightGBM (trained, all test)", **b_all["lightgbm"]},
            {"Model": "Creator Recent Average (all test)", **b_all["recent_average"]},
        ]
        s40 = rep["proof_check_2_baselines"]["sample_40_posts_all_three"]
        rows.append({"Model": "LightGBM (40-post sample)", **s40["lightgbm"]})
        rows.append({"Model": "Creator Recent Average (40-post sample)", **s40["recent_average"]})
        if s40.get("gemini_llm"):
            rows.append({"Model": "Gemini LLM Guess (40-post sample)", **s40["gemini_llm"]})
        else:
            st.caption(f"Gemini LLM baseline status: {s40['status']}")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # Check 3 & 4 Tables
        with st.expander("View detailed calibration & realized plan tables"):
            cal_rows = [
                {"Segment": seg.replace("_", " ").title(), **pc3[seg]}
                for seg in ("overall", "shorts", "long_form")
            ]
            st.dataframe(pd.DataFrame(cal_rows), use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame([
                {"Strategy": "Our Trained Planner", **ours},
                {"Strategy": "Most-Followed Baseline", **base},
            ]), use_container_width=True, hide_index=True)

        # Honest Failures
        st.markdown("#### Honest Failure Cases (Where the Model Missed Most)")
        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**Top 5 Under-Predictions (Viral Breakouts)**")
            st.dataframe(pd.DataFrame(rep["honest_failures"]["top_5_under_predictions"]), use_container_width=True, hide_index=True)
        with fc2:
            st.markdown("**Top 5 Over-Predictions (Sharp Drops)**")
            st.dataframe(pd.DataFrame(rep["honest_failures"]["top_5_over_predictions"]), use_container_width=True, hide_index=True)
