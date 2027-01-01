"""Section 2: Goal parser & Indian/standard budget extraction."""
import pytest

from brain import goal_parser, llm
from brain.contracts import GoalSpec, Topic


class TestExtractBudgetFormats:
    @pytest.mark.parametrize("text,expected", [
        ("budget is ₹10 lakh", 1_000_000),
        ("we have 10L to spend", 1_000_000),
        ("spend 10 lac on creators", 1_000_000),
        ("budget 6 lakhs", 600_000),
        ("launching with 1.5 crore", 15_000_000),
        ("we have 0.5 cr", 5_000_000),
        ("small test of 50k", 50_000),
        ("budget 50 thousand", 50_000),
        ("Rs 600000 campaign", 600_000),
        ("Rs. 6,00,000 budget", 600_000),
        ("INR 10,00,000 total", 1_000_000),
        ("budget is 10,00,000", 1_000_000),
        ("we can spend 500000", 500_000),
        ("2 crores campaign", 20_000_000),
        ("5 lacs budget", 500_000),
    ])
    def test_standard_and_indian_formats(self, text, expected):
        assert goal_parser.extract_budget(text) == expected

    @pytest.mark.parametrize("text,expected", [
        ("₹500", 500),
        ("₹4,000", 4_000),
        ("₹10,000", 10_000),
        ("₹16,000", 16_000),
        ("₹50 crore", 500_000_000),
    ])
    def test_tiny_and_huge_budgets(self, text, expected):
        assert goal_parser.extract_budget(text) == expected

    def test_missing_budget_returns_none(self):
        assert goal_parser.extract_budget("We want to launch a lip balm for college students") is None


class TestAdversarialBudgets:
    def test_non_budget_k_number_before_real_budget(self):
        text = "Launching an SPF 50 sunscreen under ₹499 for 50k college students with a ₹10 lakh budget"
        assert goal_parser.extract_budget(text) == 1_000_000

    def test_product_price_before_real_budget(self):
        text = "Launching an SPF 50 sunscreen under ₹499 with a budget of ₹10,00,000"
        assert goal_parser.extract_budget(text) == 1_000_000

    @pytest.mark.parametrize("text", [
        "budget ₹0",
        "budget 0 lakh",
    ])
    def test_zero_budget_not_positive(self, text):
        val = goal_parser.extract_budget(text)
        assert val is None or val == 0

    @pytest.mark.parametrize("text", [
        "budget -₹5 lakh",
        "budget -500000",
    ])
    def test_negative_budget_not_silently_turned_positive(self, text):
        val = goal_parser.extract_budget(text)
        assert val is None or val <= 0


class TestParseGoalResilienceAndSanitization:
    @pytest.mark.parametrize("exc", [TimeoutError("timed out"), RuntimeError("api error")])
    def test_llm_exception_falls_back_cleanly(self, monkeypatch, exc):
        def _boom(*args, **kwargs):
            raise exc

        monkeypatch.setattr(llm, "json_call", _boom)
        spec, used = goal_parser.parse_goal("Launch sunscreen with ₹6 lakh")
        assert used is False
        assert spec.budget_inr == 600_000
        assert len(spec.topics) >= 1

    def test_llm_returns_none_falls_back_cleanly(self, monkeypatch):
        """If Gemini returns None (unparseable JSON), parse_goal should fall back instead of raising AttributeError."""
        monkeypatch.setattr(llm, "json_call", lambda *args, **kwargs: None)
        spec, used = goal_parser.parse_goal("Launch sunscreen with ₹6 lakh")
        assert used is False
        assert spec.budget_inr == 600_000
        assert len(spec.topics) >= 1

    def test_sanitizes_keywords_and_avoid_terms(self, monkeypatch):
        dirty = GoalSpec(
            product="sunscreen",
            audience="students",
            topics=[
                Topic(name="spf", keywords=["  SPF ", "", "   ", "SunScreen  "]),
                Topic(name="empty_kws", keywords=[" ", ""]),
            ],
            creator_type="micro",
            avoid=[" Bleach ", "", "  TANNING  "],
            budget_inr=999_999,  # LLM value must be overridden by code
        )
        monkeypatch.setattr(llm, "json_call", lambda *args, **kwargs: dirty)
        spec, used = goal_parser.parse_goal("Launch sunscreen with ₹10 lakh")
        assert used is True
        assert spec.budget_inr == 1_000_000
        assert spec.topics[0].keywords == ["spf", "sunscreen"]
        assert spec.topics[1].keywords == []
        assert spec.avoid == ["bleach", "tanning"]

    def test_llm_returns_empty_topics(self, monkeypatch):
        empty_spec = GoalSpec(
            product="serum",
            audience="adults",
            topics=[],
            creator_type="any",
            avoid=[],
        )
        monkeypatch.setattr(llm, "json_call", lambda *args, **kwargs: empty_spec)
        spec, used = goal_parser.parse_goal("Launch serum with ₹8 lakh")
        assert used is True
        assert spec.topics == []
        assert spec.budget_inr == 800_000


class TestMissingProductDefaultsToGeneralBeauty:
    @pytest.mark.parametrize("text,expected_budget", [
        ("only micro creators", None),
        ("only micro creators with ₹5 lakh", 500_000),
    ])
    def test_no_product_overrides_hallucinated_llm_product(self, monkeypatch, text, expected_budget):
        hallucinated = GoalSpec(
            product="matte lipstick",
            audience="college students",
            topics=[Topic(name="lipstick", keywords=["lipstick", "matte"])],
            creator_type="any",
            avoid=["gloss"],
        )
        seen_temps = []

        def _fake_json(prompt, schema, system, temperature=0.2):
            seen_temps.append(temperature)
            return hallucinated.model_copy(deep=True)

        monkeypatch.setattr(llm, "json_call", _fake_json)
        spec, used = goal_parser.parse_goal(text)
        assert used is True
        assert seen_temps == [0]
        assert spec.product == "general beauty"
        assert spec.audience == "general beauty audience"
        assert spec.creator_type == "micro"
        assert [t.name for t in spec.topics] == ["skincare", "makeup", "haircare"]
        assert spec.avoid == []
        assert spec.budget_inr == expected_budget

    def test_no_product_fallback_mode_uses_general_beauty_and_tier(self, monkeypatch):
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("down")))
        spec, used = goal_parser.parse_goal("only micro creators")
        assert used is False
        assert spec.product == "general beauty"
        assert spec.audience == "general beauty audience"
        assert spec.creator_type == "micro"
        assert [t.name for t in spec.topics] == ["skincare", "makeup", "haircare"]
        assert spec.avoid == []
        assert spec.budget_inr is None

    @pytest.mark.parametrize("text,expected_budget", [
        ("Launch sunscreen for college students with ₹10 lakh", 1_000_000),
        ("Launch a lip balm for college students", None),
    ])
    def test_specific_product_preserves_llm_parsed_fields(self, monkeypatch, text, expected_budget):
        parsed = GoalSpec(
            product="sunscreen",
            audience="college students",
            topics=[Topic(name="spf protection", keywords=["spf", "sunscreen"])],
            creator_type="micro",
            avoid=["bleach"],
        )
        monkeypatch.setattr(llm, "json_call", lambda *a, **k: parsed.model_copy(deep=True))
        spec, used = goal_parser.parse_goal(text)
        assert used is True
        assert spec.product == "sunscreen"
        assert spec.audience == "college students"
        assert [t.name for t in spec.topics] == ["spf protection"]
        assert spec.avoid == ["bleach"]
        assert spec.budget_inr == expected_budget


class TestInputAndDomainGuardrails:
    @pytest.mark.parametrize("text", [
        "hello",
        "hi there",
        "how are you?",
        "test",
        "thanks",
        "namaste bro",
    ])
    def test_chitchat_inputs_rejected(self, text):
        status, msg = goal_parser.classify_goal_input(text)
        assert status == "chitchat"
        assert len(msg) > 0

    @pytest.mark.parametrize("text", [
        "asdfghjkl",
        "???",
        "qwerty",
        "zzzzzz",
    ])
    def test_gibberish_inputs_rejected(self, text):
        status, msg = goal_parser.classify_goal_input(text)
        assert status == "gibberish"
        assert len(msg) > 0

    @pytest.mark.parametrize("text", [
        "₹10 lakh",
        "budget 5 lakh",
    ])
    def test_budget_only_inputs_rejected(self, text):
        status, msg = goal_parser.classify_goal_input(text)
        assert status == "budget_only"
        assert len(msg) > 0

    @pytest.mark.parametrize("text", [
        "Launch an electric tractor",
        "Promote a crypto app with ₹10 lakh",
        "Sell gaming laptops for ₹5 lakh",
    ])
    def test_off_domain_inputs_rejected(self, text):
        status, msg = goal_parser.classify_goal_input(text)
        assert status == "out_of_domain"
        assert "beauty" in msg.lower()

    @pytest.mark.parametrize("text", [
        "coffee face scrub ₹5 lakh",
        "tea tree acne serum ₹6 lakh",
        "face wash for oily skin ₹5 lakh",
        "hair oil for hairfall ₹6 lakh",
        "body lotion for dry skin ₹8 lakh",
        "Campaign Brief: Matte Sunscreen Launch. Deliverables: 5 Reels. Deadline: Jan 15. Budget ₹10 lakh.",
        "only micro creators",
        "Launch a lip balm for college students",
        "Launch sunscreen with ₹10 lakh",
    ])
    def test_valid_beauty_and_tier_inputs_allowed(self, text):
        status, _ = goal_parser.classify_goal_input(text)
        assert status == "ok"

    @pytest.mark.parametrize("text", [
        (
            "Spend It Right: Team Plan. A plan from December 27 to the January 6 deadline, "
            "for a team of four. Everyone owns one piece. Example campaign: sunscreen with ₹10 lakh."
        ),
        (
            "Curriculum Vitae. Education: B.Tech Computer Science, CGPA 8.9. "
            "Work Experience: Oil & gas supply chain analyst, hand-coded dashboards."
        ),
        (
            "Tax Invoice #4021. GSTIN: 27AABCU9603R1ZM. Bill To: Acme Corp. "
            "Subtotal: ₹42,372. Total Payable: ₹50,000."
        ),
    ])
    def test_non_brief_documents_rejected(self, text):
        status, msg = goal_parser.classify_goal_input(text)
        assert status == "non_brief_doc"
        assert "campaign brief" in msg.lower()

    def test_fallback_marks_long_or_non_beauty_text_invalid(self, monkeypatch):
        def _boom(*args, **kwargs):
            raise RuntimeError("rate limited")

        monkeypatch.setattr(llm, "json_call", _boom)
        long_doc = "Launching a sunscreen with ₹10 lakh. " + ("Details about schedule and workflow. " * 20)
        spec_long, used_long = goal_parser.parse_goal(long_doc)
        assert used_long is False
        assert spec_long.is_valid_campaign is False

        spec_non_beauty, used_nb = goal_parser.parse_goal("Quarterly logistics review for ₹10 lakh")
        assert used_nb is False
        assert spec_non_beauty.is_valid_campaign is False

        spec_short, used_short = goal_parser.parse_goal("Launch sunscreen with ₹6 lakh")
        assert used_short is False
        assert spec_short.is_valid_campaign is True
