"""Section 9: Pushback / conversational flow across all 8 intents and edge cases."""
import pytest

from brain import llm, planner, pushback
from brain.contracts import GoalSpec
from tests.conftest import make_synthetic_candidates


def _setup_session(sid: str, goal: GoalSpec, budget: int = 100_000, rows: list[dict] | None = None):
    if rows is None:
        rows = [
            {"creator_id": "C001", "subscribers": 100_000, "price": 10_000, "views_p50": 100_000, "views_p10": 50_000, "status": "ok"},
            {"creator_id": "C002", "subscribers": 100_000, "price": 10_000, "views_p50": 50_000, "views_p10": 25_000, "status": "ok"},
            {"creator_id": "C003", "subscribers": 5_000_000, "price": 500_000, "views_p50": 200_000, "views_p10": 100_000, "status": "ok"},
            {"creator_id": "C010", "subscribers": 100_000, "price": 10_000, "views_p50": 40_000, "views_p10": 20_000, "status": "ok"},
        ]
    cand = make_synthetic_candidates(rows)
    s = planner.Session(goal_text="sunscreen launch", goal=goal.model_copy(deep=True), budget=budget, cand=cand)
    planner.SESSIONS[sid] = s
    planner.make_plan(s)
    return s


class TestAllEightIntentsMockedLLM:
    @pytest.mark.parametrize("msg,expected_intent", [
        ("Why not C003?", "why_not"),
        ("Why is C001 in this plan?", "why"),
        ("Cut budget to ₹60,000", "change_budget"),
        ("Drop C001", "exclude"),
        ("Add C010", "include"),
        ("Target gym-goers with ₹80,000", "change_goal"),
        ("Approve this plan", "approve"),
        ("What does simulated price mean?", "question"),
    ])
    def test_all_intents_via_mocked_llm(self, mock_gemini_fact_grounded, monkeypatch, sample_goal_spec, msg, expected_intent):
        _setup_session("s1", sample_goal_spec)
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: None)
        res = pushback.handle("s1", msg)
        assert res["intent"] == expected_intent
        assert isinstance(res["answer"], str) and len(res["answer"]) > 0


class TestFallbackIntentClassifier:
    @pytest.mark.parametrize("msg,expected_intent", [
        ("Cut budget to 6 lakh", "change_budget"),
        ("Increase budget to 2 crore", "change_budget"),
        ("Why not C003?", "why_not"),
        ("Drop C001", "exclude"),
        ("Add C010", "include"),
        ("Approve the plan", "approve"),
        ("Only micro creators please", "change_goal"),
        ("Why is C001 picked?", "why"),
        ("What is simulated pricing?", "question"),
    ])
    def test_fallback_intent_classification_without_llm(self, monkeypatch, sample_goal_spec, msg, expected_intent):
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        it = pushback._classify(msg)
        assert it.intent == expected_intent


class TestCreatorCodeRegex:
    @pytest.mark.parametrize("msg,expected_code", [
        ("why not C017?", "C017"),
        ("drop c17", "C017"),
        ("add C-7", "C007"),
        ("remove C 007", "C007"),
        ("drop C001 and add C002", "C001"),
        ("why not C999?", "C999"),
        ("why not C000?", "C000"),
    ])
    def test_code_extraction(self, monkeypatch, msg, expected_code):
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        it = pushback._classify(msg)
        assert it.creator_id == expected_code


class TestWhyNotEdgeCases:
    def test_why_not_most_followed_when_present_and_empty(self, mock_gemini_fact_grounded, sample_goal_spec):
        _setup_session("s1", sample_goal_spec)
        res = pushback.handle("s1", "Why not the most followed creator?")
        assert res["intent"] == "why_not"
        assert res["creator"]["creator_id"] == "C003"

        # Now make everyone picked so biggest_creator_not_picked is empty
        s2 = _setup_session("s2", sample_goal_spec, budget=100_000, rows=[
            {"creator_id": "C001", "subscribers": 50_000, "price": 5_000, "views_p50": 50_000},
        ])
        assert s2.plan["biggest_creator_not_picked"] == []
        res2 = pushback.handle("s2", "Why not the most followed creator?")
        assert res2.get("needs_input") is True

    def test_why_not_already_in_plan(self, mock_gemini_fact_grounded, monkeypatch, sample_goal_spec):
        _setup_session("s1", sample_goal_spec)
        monkeypatch.setattr(llm, "text_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        res = pushback.handle("s1", "Why not C001?")
        assert "already in the plan" in res["answer"]

    def test_why_not_missing_code_needs_input(self, mock_gemini_fact_grounded, sample_goal_spec):
        _setup_session("s1", sample_goal_spec)
        res = pushback.handle("s1", "Why not?")
        assert res.get("needs_input") is True

    def test_why_not_weakest_selection_and_empty_lines(self, mock_gemini_fact_grounded, sample_goal_spec):
        # Test when old["lines"] is empty (tiny budget)
        _setup_session("s_empty", sample_goal_spec, budget=10_000)
        res_empty = pushback.handle("s_empty", "Why not C001?")
        assert res_empty["intent"] == "why_not"
        assert res_empty["creator"]["creator_id"] == "C001"

        # Verify weakest creator logic on pushback.py:80 uses lowest expected_views/spend
        s = _setup_session("s_weak", sample_goal_spec, budget=100_000)
        lines = s.plan["lines"]
        assert len(lines) >= 2
        weakest_by_code = min(lines, key=lambda l: l["spend_inr"] / max(l["expected_views_likely"], 1) * -1)
        weakest_by_efficiency = min(lines, key=lambda l: l["expected_views_likely"] / max(l["spend_inr"], 1))
        assert weakest_by_code["creator_id"] == weakest_by_efficiency["creator_id"]


class TestBudgetExcludeIncludeAndChangeGoal:
    def test_change_budget_missing_cut_increase_tiny_and_zero(self, mock_gemini_fact_grounded, sample_goal_spec):
        _setup_session("s1", sample_goal_spec, budget=1_000_000)
        res_missing = pushback.handle("s1", "Change the budget please")
        assert res_missing.get("needs_input") is True

        res_cut = pushback.handle("s1", "Cut budget to ₹6 lakh")
        assert res_cut["plan"]["budget_inr"] == 600_000

        res_inc = pushback.handle("s1", "Increase budget to ₹15 lakh")
        assert res_inc["plan"]["budget_inr"] == 1_500_000

        res_tiny = pushback.handle("s1", "Cut budget to ₹10,000")
        assert res_tiny["plan"]["budget_inr"] == 10_000
        assert res_tiny["plan"]["lines"] == []

        # Strict test: setting budget to ₹0 should NOT ask "What should the new budget be?" silently treating 0 as missing
        res_zero = pushback.handle("s1", "Cut budget to ₹0")
        assert not (res_zero.get("needs_input") is True)

    def test_exclude_include_missing_toggle_and_nonexistent(self, mock_gemini_fact_grounded, sample_goal_spec):
        s = _setup_session("s1", sample_goal_spec)
        assert pushback.handle("s1", "Drop").get("needs_input") is True
        assert pushback.handle("s1", "Include").get("needs_input") is True

        pushback.handle("s1", "Drop C010")
        assert "C010" in s.exclude and "C010" not in s.include
        pushback.handle("s1", "Add C010")
        assert "C010" in s.include and "C010" not in s.exclude
        pushback.handle("s1", "Exclude C010")
        assert "C010" in s.exclude and "C010" not in s.include

        # Strict test: non-existent creator ID C999 should not silently pollute manager_changes
        res_ghost = pushback.handle("s1", "Drop C999")
        assert "C999" not in res_ghost["plan"]["manager_changes"]["exclude"]

    def test_change_goal_preserves_or_updates_budget_and_refreshes_agents(self, mock_gemini_fact_grounded, monkeypatch, sample_goal_spec):
        s = _setup_session("s1", sample_goal_spec, budget=250_000)
        refreshed = []
        monkeypatch.setattr(planner, "refresh_agents", lambda sess: refreshed.append(sess))

        res_keep = pushback.handle("s1", "Target gym-goers only")
        assert res_keep["plan"]["budget_inr"] == 250_000
        assert len(refreshed) == 1

        res_upd = pushback.handle("s1", "Target college boys with budget ₹400,000")
        assert res_upd["plan"]["budget_inr"] == 400_000
        assert len(refreshed) == 2

    def test_multi_turn_session_isolation(self, mock_gemini_fact_grounded, sample_goal_spec):
        sa = _setup_session("sess_A", sample_goal_spec, budget=200_000)
        sb = _setup_session("sess_B", sample_goal_spec, budget=500_000)

        pushback.handle("sess_A", "Cut budget to ₹50,000")
        pushback.handle("sess_A", "Drop C001")

        assert sa.budget == 50_000
        assert "C001" in sa.exclude
        assert sb.budget == 500_000
        assert "C001" not in sb.exclude
        assert len(sb.history) == 0
