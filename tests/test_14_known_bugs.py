"""Section 14: regression tests for all bugs fixed during the audit (BUG-01 through BUG-20).

Every test here asserts the CORRECT behaviour strictly (no xfail markers).
IDs (BUG-xx) map 1:1 to AUDIT_REPORT.md.
"""
from unittest.mock import MagicMock

import pandas as pd
import pytest
import requests

import main
from brain import allocator, data, explainer, goal_parser, llm, number_guard, planner, pushback
from tests.conftest import make_synthetic_candidates


def _session(sid, goal, budget=1_000_000, rows=None):
    rows = rows or [
        {"creator_id": "C001", "price": 10_000, "views_p50": 100_000, "views_p10": 50_000},
        {"creator_id": "C002", "price": 10_000, "views_p50": 50_000, "views_p10": 25_000},
        {"creator_id": "C003", "price": 900_000, "views_p50": 400_000, "views_p10": 200_000},
        {"creator_id": "C010", "price": 10_000, "views_p50": 40_000, "views_p10": 20_000},
    ]
    s = planner.Session(goal_text="sunscreen launch", goal=goal.model_copy(deep=True), budget=budget,
                        cand=make_synthetic_candidates(rows))
    planner.SESSIONS[sid] = s
    planner.make_plan(s)
    return s


# ----------------------------------------------------------------------------- goal parser
class TestBudgetExtractionFalsePositives:
    @pytest.mark.parametrize("text", [
        "Launching an SPF 50 sunscreen under ₹499",
        "Launch sunscreen priced at Rs 499 for college students",
        "Launch sunscreen for 50k college students",
    ])
    def test_non_budget_numbers_must_not_become_the_budget(self, text):
        # BUG-01
        assert goal_parser.extract_budget(text) is None

    def test_hindi_lakh_not_parsed_as_six_rupees(self):
        # BUG-02
        assert goal_parser.extract_budget("₹6 लाख में plan बनाओ") in (None, 600_000)


# ----------------------------------------------------------------------------- pushback
class TestPushbackBugs:
    def test_relative_budget_change_is_not_treated_as_absolute(self, sample_goal_spec, monkeypatch):
        # BUG-03
        s = _session("s", sample_goal_spec, budget=1_000_000)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        res = pushback.handle("s", "Cut the budget by ₹2 lakh")
        assert s.budget != 200_000
        assert s.budget == 800_000 or res.get("needs_input") is True

    def test_change_goal_never_sets_non_positive_budget(self, sample_goal_spec, monkeypatch):
        # BUG-04
        s = _session("s", sample_goal_spec, budget=1_000_000)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        pushback.handle("s", "Target gym-goers, reduce budget to -₹5 lakh")
        assert s.budget > 0

    @pytest.mark.parametrize("msg", ["I do not approve", "don't approve this plan", "Disapprove"])
    def test_negated_approval_is_not_approval(self, monkeypatch, msg):
        # BUG-05
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        assert pushback._classify(msg).intent != "approve"

    @pytest.mark.parametrize("msg,intent", [("Why was C001 added?", "why"), ("What is the address of the creator?", "question")])
    def test_add_substring_does_not_trigger_include(self, monkeypatch, msg, intent):
        # BUG-06
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        assert pushback._classify(msg).intent == intent

    def test_why_not_mentioning_budget_stays_why_not(self, monkeypatch):
        # BUG-07
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        assert pushback._classify("Why not C003 given a 6 lakh budget?").intent == "why_not"

    def test_unaffordable_include_is_not_silent(self, sample_goal_spec, monkeypatch):
        # BUG-09
        _session("s", sample_goal_spec, budget=100_000)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        res = pushback.handle("s", "Add C003")  # price 9,00,000 > budget 1,00,000
        plan = res["plan"]
        in_plan = any(l["creator_id"] == "C003" for l in plan["lines"])
        listed = "C003" in plan["manager_changes"]["include"]
        explained = any(w in res["answer"].lower() for w in ("cannot", "can't", "could not", "afford", "exceeds", "too expensive", "does not fit"))
        assert in_plan or not listed or explained

    def test_compound_message_applies_both_actions(self, sample_goal_spec, monkeypatch):
        # BUG-10
        s = _session("s", sample_goal_spec, budget=1_000_000)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        pushback.handle("s", "Cut the budget to ₹6 lakh and drop C001")
        assert s.budget == 600_000 and "C001" in s.exclude

    def test_vitamin_c_is_not_a_creator_code(self, monkeypatch):
        # BUG-14
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        assert pushback._classify("vitamin C 30 days sunscreen").creator_id is None

    def test_refuse_approving_empty_plan(self, sample_goal_spec, monkeypatch):
        # BUG-20
        s = _session("s_empty_app", sample_goal_spec, budget=4_000)
        assert s.plan["lines"] == []
        res = pushback.handle("s_empty_app", "Approve this plan")
        assert s.approved is False
        assert res["plan"]["approved"] is False
        assert res.get("needs_input") is True


# ----------------------------------------------------------------------------- explainer / number guard
class TestExplainerAndGuardBugs:
    def test_empty_llm_text_falls_back_to_template(self, monkeypatch):
        # BUG-08
        monkeypatch.setattr(llm, "text_call", lambda *a, **k: "")
        res = explainer.explain("Present plan", {"budget_inr": 1_000_000}, "safe template")
        assert res["source"] == "template" and res["text"] == "safe template"

    def test_budget_off_by_1000x_is_flagged(self):
        # BUG-12
        assert number_guard.find_invented("Budget 1,000 rupees", {"budget_inr": 1_000_000}) != []

    def test_rupees_nan_does_not_raise(self):
        # BUG-13b
        assert isinstance(explainer.rupees(float("nan")), str)


# ----------------------------------------------------------------------------- data layer / allocator / planner / api
class TestDataBugs:
    def test_tier_nan_is_not_macro(self):
        # BUG-13
        assert data.tier(float("nan")) != "macro"

    def test_keyword_matches_whole_words_not_inner_substrings(self):
        # BUG-15
        assert not data.keyword_mask(pd.Series(["instant glow serum"]), ["tan"]).iloc[0]


class TestAllocatorPlannerAndApiFixes:
    def test_price_for_half_up_rounding_and_nan(self):
        # BUG-16
        assert allocator.price_for(65_000) == 7_000
        assert allocator.price_for(float("nan")) == 5_000

    def test_session_id_length_max_sessions_and_cors(self, sample_goal_spec, monkeypatch):
        # BUG-18
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        monkeypatch.setattr(planner, "MAX_SESSIONS", 3)
        sids = [planner.new_session("test", sample_goal_spec, 100_000)[0] for _ in range(5)]
        assert all(len(sid) == 32 for sid in sids)
        assert len(planner.SESSIONS) == 3
        assert sids[-1] in planner.SESSIONS
        assert sids[0] not in planner.SESSIONS
        assert "*" not in main._ORIGINS

    def test_make_plan_on_empty_candidate_frame_and_cand_scored_field(self, sample_goal_spec):
        # BUG-19
        assert "cand_scored" in planner.Session.__dataclass_fields__
        empty_cand = make_synthetic_candidates([{"creator_id": "C001"}]).iloc[0:0]
        s = planner.Session(goal_text="empty", goal=sample_goal_spec, budget=100_000, cand=empty_cand)
        plan = planner.make_plan(s)
        assert plan["lines"] == []
        assert "no creators" in plan["labels"]["predictions"].lower()


# ----------------------------------------------------------------------------- UI
def _ui_plan(budget=1_000_000):
    line = {"creator_id": "C001", "tier": "micro", "subscribers": 50_000, "posts": 2,
            "price_per_post_inr_simulated": 5_000, "spend_inr": 10_000,
            "expected_views_low": 1_000, "expected_views_likely": 5_000, "expected_views_high": 9_000,
            "topic": "sunscreen & spf", "topic_trend": "rising", "topic_lift": 1.1, "topic_posts": 5,
            "brand_fit": 0.7, "status": "cautious", "status_reason": "numbers need checking",
            "activity_status": "slowing", "days_since_last_post": 40.0, "posts_last_30d": 1, "lifetime_uploads": 100}
    return {
        "as_of_date": "2026-12-28", "views_cutoff_date": "2026-11-28", "goal": {}, "budget_inr": budget,
        "spent_inr": 10_000, "left_inr": budget - 10_000, "lines": [line],
        "totals": {"creators": 1, "posts": 2, "expected_views_low": 1_000, "expected_views_likely": 5_000,
                   "expected_views_high": 9_000, "inr_per_1000_views_likely": 2000.0, "range_note": ""},
        "trends": [{"topic": "sunscreen & spf", "growth": 0.2, "label": "rising", "recent_posts": 20, "dec_posts": 5, "dec_volume_growth": 0.3},
                   {"topic": "obscure", "growth": None, "label": "unknown", "recent_posts": 2, "dec_posts": 0, "dec_volume_growth": None}],
        "conflicts": [{"creator_id": "C001", "trend_scout": "rising", "influencer_intel": "likely 5,000 views per post",
                       "campaign_auditor": "no new posts", "rule": "hot_topic_vs_unverified_numbers", "decision": "kept", "note": ""}],
        "given_up": [{"creator_id": "C002", "value_per_1000_inr": 12.5, "why_not": "lower value"}],
        "biggest_creator_not_picked": [{"creator_id": "C003", "subscribers": 5_000_000, "why_not": "costs > 30%"}],
        "risks": ["C001: only 3 past posts"], "labels": {"prices": "SIMULATED", "predictions": "lgbm", "data": "yt"},
        "manager_changes": {"include": [], "exclude": []}, "approved": False,
    }


def _ui_card():
    return {"creator_id": "C001", "tier": "micro", "subscribers": 50_000, "price_per_post_inr_simulated": 5_000,
            "views_low": 1_000, "views_likely": 5_000, "views_high": 9_000, "topic": "sunscreen & spf",
            "topic_trend": "rising", "topic_lift": 1.1, "topic_posts": 5, "brand_fit": 0.7, "content_tags": ["skincare"],
            "auditor_flags": ["check this"], "status": "cautious", "status_reason": "x", "value_rank": 3,
            "expected_views_per_1000_inr": 1.0, "posts_in_plan": 2, "why_not": "", "lifetime_uploads": None,
            "activity_status": "slowing", "days_since_last_post": None, "posts_last_30d": 0}


def _run_cut_budget_flow(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from tests.test_12_ui_and_proof_checks import UI_PATH

    get_resp = MagicMock(status_code=200)
    get_resp.json.return_value = _ui_card()
    monkeypatch.setattr(requests, "get", lambda *a, **k: get_resp)
    post_resp = MagicMock(status_code=200)
    post_resp.json.return_value = {
        "intent": "change_budget", "plan": _ui_plan(600_000), "answer": "NEW ANSWER",
        "diff": {"budget_before_inr": 1_000_000, "budget_after_inr": 600_000, "likely_views_before": 9, "likely_views_after": 5, "changes": []},
        "explanation_meta": {"source": "gemini", "number_check": "passed"},
    }
    monkeypatch.setattr(requests, "post", lambda *a, **k: post_resp)

    at = AppTest.from_file(str(UI_PATH))
    at.session_state["session_id"] = "sid"
    at.session_state["plan"] = _ui_plan()
    at.session_state["explanation"] = "OLD_EXPLANATION_FOR_10_LAKH_PLAN"
    at.session_state["explanation_meta"] = {"source": "gemini", "number_check": "passed"}
    at.session_state["goal_parsed_by"] = "gemini"
    at.run(timeout=20)
    assert not at.exception
    next(b for b in at.button if b.label.startswith("Cut budget")).click().run(timeout=20)
    return at


class TestUiReplanFlow:
    def test_populated_plan_renders_and_replan_updates_kpis(self, monkeypatch):
        at = _run_cut_budget_flow(monkeypatch)
        assert not at.exception
        assert any("₹6,00,000" in str(m.value) for m in at.metric)
        assert any("NEW ANSWER" in m.value for m in at.markdown)

    def test_briefing_box_refreshed_after_replan(self, monkeypatch):
        # BUG-11
        at = _run_cut_budget_flow(monkeypatch)
        assert not any("OLD_EXPLANATION_FOR_10_LAKH_PLAN" in m.value for m in at.markdown)
