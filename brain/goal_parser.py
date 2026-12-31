"""Plain-language goal -> GoalSpec. Gemini extracts words; the budget is taken from the text by code."""
import re
from typing import Optional

from brain import llm
from brain.contracts import GoalSpec, Topic

SYSTEM = """You turn a brand manager's campaign goal into structured fields for planning YouTube creator campaigns
in the Indian beauty / personal-care space.
Rules:
- product, audience: short phrases.
- topics: 3-5 content topics the audience watches that fit the product. For each, give 4-10 lowercase keywords
  that literally appear in YouTube titles (English plus common Hinglish, e.g. 'spf', 'sunscreen', 'skincare routine',
  'college', 'tan', 'oily skin'). Keep keywords short so they match titles.
- creator_type: infer from the goal (students/budget launch -> 'micro' or 'mid'; mass awareness -> 'any').
- avoid: lowercase title words for content that would clash with the brand (infer sensible ones, e.g. for
  sunscreen: 'tanning', 'bleach'). Keep it to real risks.
- If the message does NOT mention a specific product, set product to 'general beauty' and return 3 broad
  Indian beauty topics (skincare, makeup, haircare). NEVER invent a specific product such as 'matte lipstick' or 'sunscreen'.
- If the message does NOT mention a specific audience, set audience to 'general beauty audience'. NEVER invent
  an audience such as 'college students'.
- NEVER invent numbers. Leave budget_inr null; code fills it.
"""

# Devanagari amounts are normalised to the English units below before parsing (BUG-02).
_HINDI_UNITS = [
    (re.compile("करो(?:ड़|ड़|ड)"), "crore"),
    (re.compile("लाख"), "lakh"),
    (re.compile("ह(?:ज़|ज़|ज)ार"), "thousand"),
]

_UNITS = {"crores": 10_000_000, "crore": 10_000_000, "cr": 10_000_000,
          "lakhs": 100_000, "lakh": 100_000, "lacs": 100_000, "lac": 100_000, "l": 100_000,
          "k": 1_000, "thousand": 1_000}

_BUDGET_PATTERNS = [
    # 1. Currency + number + unit
    (True, re.compile(r"(?<!\w)(?P<neg>-)?\s*(?:rs\.?|inr)\s*(?P<neg2>-)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>crores?|cr|lakhs?|lacs?|l|k|thousand)\b")),
    # 2. Number + unit
    (False, re.compile(r"(?<!\w)(?P<neg>-)?(?P<num>\d+(?:\.\d+)?)\s*(?P<unit>crores?|cr|lakhs?|lacs?|l|k|thousand)\b")),
    # 3. Currency + number
    (True, re.compile(r"(?<!\w)(?P<neg>-)?\s*(?:rs\.?|inr)\s*(?P<neg2>-)?(?P<num>[\d,]+(?:\.\d+)?)\b")),
    # 4. Bare comma-formatted or >=5-digit number
    (False, re.compile(r"(?<!\w)(?P<neg>-)?(?P<num>\d{1,3}(?:,\d{2,3})+|\d{5,})\b")),
]

_BUDGET_CTX_RE = re.compile(r"\b(?:budget|spend|spending|allocate|allocation|cut|increase|reduce|campaign|total|have)\b")
_PRICE_CUE_RE = re.compile(r"\b(?:under|mrp|priced|price|at|only|just|each|per|worth)\b")
_AUDIENCE_CUE_RE = re.compile(r"\b(?:students|users|people|followers|subscribers|views|customers|audience|buyers)\b")


def extract_budget(text: str) -> Optional[int]:
    """₹10,00,000 / 10 lakh / 6L / Rs 600000 / 1.5 crore -> int rupees."""
    t = text.lower()
    for hindi, english in _HINDI_UNITS:
        t = hindi.sub(" " + english + " ", t)
    t = re.sub(r"-\s*₹", " -rs ", t).replace("₹", " rs ")
    covered: list[tuple[int, int]] = []
    candidates: list[tuple[int, int, int, int]] = []  # (score, abs_value, -start, value)

    for has_currency, pat in _BUDGET_PATTERNS:
        for m in pat.finditer(t):
            s, e = m.span()
            if any(s < ce and e > cs for cs, ce in covered):
                continue
            covered.append((s, e))
            gd = m.groupdict()
            sign = -1 if (gd.get("neg") or gd.get("neg2")) else 1
            num = float(gd["num"].replace(",", ""))
            unit = gd.get("unit")
            val = sign * int(num * _UNITS[unit] if unit else num)

            score = 0
            window = t[max(0, s - 25): min(len(t), e + 20)]
            if _BUDGET_CTX_RE.search(window):
                score += 3
            if _PRICE_CUE_RE.search(t[max(0, s - 12): s]):
                score -= 3
            if not has_currency and unit in ("k", "thousand") and _AUDIENCE_CUE_RE.search(t[e: min(len(t), e + 25)]):
                score -= 4
            if has_currency:
                score += 2
            if unit in ("crore", "crores", "cr", "lakh", "lakhs", "lac", "lacs", "l"):
                score += 2
            # A number that only looks like a product price / audience size is NOT a budget (BUG-01).
            # Bare numbers with no currency, unit or budget wording must have positive evidence.
            min_score = 1 if (not has_currency and unit is None) else 0
            if score < min_score:
                continue
            candidates.append((score, abs(val), -s, val))

    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


_BROAD_BEAUTY_TOPICS = [
    Topic(name="skincare", keywords=["skincare", "skin care", "serum", "moisturi", "sunscreen", "face wash", "glow"]),
    Topic(name="makeup", keywords=["makeup", "make up", "lipstick", "foundation", "kajal", "eyeliner", "blush", "lip"]),
    Topic(name="haircare", keywords=["hair", "shampoo", "hairstyle", "conditioner", "hairfall", "scalp"]),
]

_GENERIC_WORDS = frozenset({
    "only", "just", "micro", "mid", "macro", "creator", "creators", "influencer", "influencers",
    "channel", "channels", "youtuber", "youtubers", "tier", "any", "all", "budget", "spend",
    "spending", "allocate", "allocation", "campaign", "plan", "launch", "launching", "promote",
    "promoting", "marketing", "brand", "we", "i", "want", "need", "have", "are", "is", "to",
    "for", "with", "of", "a", "an", "the", "in", "on", "and", "or", "my", "our", "me", "us",
    "please", "use", "using", "pick", "find", "give", "show", "get", "best", "top", "good",
    "low", "high", "small", "big", "under", "around", "about", "approx", "total", "rs", "inr",
    "rupee", "rupees", "lakh", "lakhs", "lac", "lacs", "crore", "crores", "cr", "thousand",
    "k", "l", "by", "from", "at", "make", "build", "create",
})


def _infer_creator_type(text: str) -> Optional[str]:
    low = text.lower()
    for t in ("micro", "mid", "macro"):
        if re.search(rf"\b{t}\b", low):
            return t
    return None


def _has_specific_product_or_topic(text: str) -> bool:
    t = text.lower()
    for hindi, english in _HINDI_UNITS:
        t = hindi.sub(" " + english + " ", t)
    t = t.replace("₹", " ")
    t = re.sub(r"[\d,]+(?:\.\d+)?", " ", t)
    words = re.findall(r"[a-z]+", t)
    remaining = [w for w in words if w not in _GENERIC_WORDS]
    return bool(remaining)


def _fallback(text: str) -> GoalSpec:
    """Used only if Gemini is unreachable, so the demo never dies."""
    creator_type = _infer_creator_type(text) or "any"
    return GoalSpec(
        product="skincare product", audience="young adults",
        topics=[Topic(name="sunscreen & spf", keywords=["sunscreen", "spf", "sun protection", "tan"]),
                Topic(name="skincare routine", keywords=["skincare", "skin care", "routine", "serum", "moisturi"]),
                Topic(name="oily & acne skin", keywords=["oily skin", "acne", "pimple", "glow"])],
        creator_type=creator_type, avoid=["bleach", "tanning"])


def parse_goal(text: str) -> tuple[GoalSpec, bool]:
    """Returns (spec, used_llm)."""
    try:
        spec: GoalSpec = llm.json_call(text, GoalSpec, SYSTEM, temperature=0)
        if spec is None:
            raise ValueError("Gemini returned empty parsed GoalSpec")
        used = True
    except Exception as e:
        print("Goal parser fell back to defaults:", type(e).__name__, e)
        spec, used = _fallback(text), False
    if not _has_specific_product_or_topic(text):
        spec.product = "general beauty"
        spec.audience = "general beauty audience"
        spec.topics = [t.model_copy(deep=True) for t in _BROAD_BEAUTY_TOPICS]
        spec.avoid = []
        inferred_tier = _infer_creator_type(text)
        if inferred_tier is not None:
            spec.creator_type = inferred_tier
    spec.budget_inr = extract_budget(text)
    for t in spec.topics:
        t.keywords = [k.lower().strip() for k in t.keywords if k.strip()]
    spec.avoid = [a.lower().strip() for a in spec.avoid if a.strip()]
    return spec, used