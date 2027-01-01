"""Section 10: Number Guard and Explainer templates/formatting/retries."""
import pytest

from brain import explainer, llm, number_guard


class TestNumberGuard:
    def test_allows_small_exact_indian_western_scaled_and_pct(self):
        facts = {
            "budget_inr": 1_000_000,
            "expected_views_likely": 250_000,
            "growth": 0.34,
            "decline": -0.15,
            "creator_id": "C014",
        }
        text = (
            "With 5 creators, budget is ₹10,00,000 (1,000,000 or 10 lakh or 1M or 0.1 crore), "
            "views 250k (2.5 lakh), topic up 34% while another is down 15%. Creator C014 picked."
        )
        assert number_guard.find_invented(text, facts) == []

    def test_catches_hallucinated_numbers(self):
        facts = {"budget_inr": 1_000_000, "spent_inr": 990_000, "creator_id": "C014"}
        assert "10,000,000" in number_guard.find_invented("Budget is 10,000,000 rupees", facts)
        assert "450" in number_guard.find_invented("CPM is ₹450 per 1k", facts)
        assert "2025" in number_guard.find_invented("Based on 2025 data", facts)
        assert "999" in number_guard.find_invented("We picked C999", facts)

    def test_blind_100x_scaling_should_not_allow_100x_budget(self):
        """100,000,000 is 100x the ₹10,00,000 budget and must be rejected as invented."""
        facts = {"budget_inr": 1_000_000}
        bad = number_guard.find_invented("Total budget is ₹100,000,000", facts)
        assert "100,000,000" in bad

    def test_fabricated_low_creator_code_should_be_caught(self):
        """Fabricated creator code C009 (absent from facts) should not slip past v <= 10."""
        facts = {"budget_inr": 1_000_000, "creator_id": "C001"}
        bad = number_guard.find_invented("We recommend C009 for this campaign.", facts)
        assert len(bad) > 0

    def test_malformed_numeric_tokens_do_not_crash(self):
        facts = {"budget_inr": 100_000}
        res = number_guard.find_invented("See section 12. and tuple 1,2,3.", facts)
        assert isinstance(res, list)


class TestExplainerRetriesAndFallback:
    def test_retry_after_hallucination_succeeds_on_second_attempt(self, monkeypatch):
        calls = []

        def _fake_text(prompt, system, temperature=0.4):
            calls.append(prompt)
            if len(calls) == 1:
                return "We will reach 99,999,999 views."
            return "Budget is ₹10,00,000 (simulated)."

        monkeypatch.setattr(llm, "text_call", _fake_text)
        res = explainer.explain("Present plan", {"budget_inr": 1_000_000}, "fallback")
        assert len(calls) == 2
        assert "99,999,999" in calls[1]
        assert res["source"] == "gemini"
        assert res["number_check"] == "passed"

    def test_both_attempts_hallucinate_uses_template_fallback(self, monkeypatch):
        monkeypatch.setattr(llm, "text_call", lambda *a, **k: "Guaranteed 88,888,888 views!")
        res = explainer.explain("Present plan", {"budget_inr": 1_000_000}, "safe template")
        assert res["source"] == "template"
        assert res["text"] == "safe template"
        assert "88,888,888" in res["number_check"]

    def test_llm_exception_uses_template_unavailable(self, monkeypatch):
        monkeypatch.setattr(llm, "text_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
        res = explainer.explain("Present plan", {"budget_inr": 1_000_000}, "safe template")
        assert res["source"] == "template"
        assert res["text"] == "safe template"
        assert res["number_check"] == "gemini unavailable"


class TestRupeesAndPlanTemplate:
    @pytest.mark.parametrize("amount,expected", [
        (0, "₹0"),
        (500, "₹500"),
        (5_000, "₹5,000"),
        (100_000, "₹1,00,000"),
        (1_000_000, "₹10,00,000"),
        (10_000_000, "₹1,00,00,000"),
        (-500, "-₹500"),
        (-5_000, "-₹5,000"),
        (-1_000_000, "-₹10,00,000"),
    ])
    def test_rupees_formatting(self, amount, expected):
        assert explainer.rupees(amount) == expected

    def test_plan_template_with_empty_lines_and_risks(self):
        plan = {
            "budget_inr": 10_000,
            "spent_inr": 0,
            "lines": [],
            "totals": {
                "creators": 0,
                "posts": 0,
                "expected_views_low": 0,
                "expected_views_likely": 0,
                "expected_views_high": 0,
            },
            "risks": [],
        }
        txt = explainer.plan_template(plan)
        assert "₹10,000" in txt
        assert "0 creators" in txt
        assert "Biggest bets: ." not in txt
        assert "₹17,000" in txt
