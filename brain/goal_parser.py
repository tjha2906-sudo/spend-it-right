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
- Set is_valid_campaign = false if the input is just a greeting, small talk, random gibberish, a general
  non-campaign question, or a non-brief document such as a team/project plan, resume/CV, invoice, academic
  paper, or technical spec (even if it mentions beauty terms as examples).
- Set is_beauty_domain = false if the product is clearly outside beauty / personal care / grooming / fragrance /
  hygiene (e.g., cars, laptops, crypto, real estate, restaurants, pet supplies).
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


_BEAUTY_KEYWORDS = frozenset({
    "beauty", "skin", "skincare", "sunscreen", "spf", "tan", "detan", "acne", "pimple", "glow",
    "serum", "moisturi", "cream", "lotion", "cleanser", "toner", "scrub", "exfoliat", "lip",
    "lipstick", "balm", "tint", "gloss", "makeup", "foundation", "concealer", "kajal", "eyeliner",
    "mascara", "blush", "primer", "compact", "highlighter", "bronzer", "contour", "eyeshadow",
    "hair", "shampoo", "conditioner", "hairfall", "dandruff", "scalp", "keratin", "bridal",
    "bride", "dulhan", "shaadi", "mehendi", "mehndi", "grwm", "grooming", "beard", "perfume",
    "fragrance", "deo", "deodorant", "attar", "mist", "soap", "bath", "hygiene", "nail", "wax",
    "razor", "trimmer", "derma", "cosmetic", "ayurved", "ubtan", "multani", "aloe", "niacinamide",
    "retinol", "salicylic", "hyaluronic", "collagen", "biotin", "charcoal", "pigment", "salon",
    "spa", "peel", "oily", "matte", "dewy",
})

_BEAUTY_PHRASES = (
    "face wash", "body wash", "shower gel", "hair oil", "beard oil", "essential oil", "facial oil",
    "body lotion", "body butter", "body mist", "body scrub", "hand cream", "foot cream",
    "eye cream", "under eye", "dark circles", "dark spots", "face pack", "face mask", "sheet mask",
    "clay mask", "hair mask", "face scrub", "lip balm", "lip tint", "lip gloss", "lip oil",
    "nail polish", "personal care", "skin care", "hair care", "dry skin", "oily skin", "dry hair",
    "sensitive skin", "skincare routine", "haircare routine", "beauty routine", "aloe vera",
    "rose water", "mineral sunscreen", "setting powder", "compact powder", "face powder",
    "vitamin c serum", "aloe gel",
)

_STRONG_NON_BRIEF_CUES = (
    "curriculum vitae", "work experience", "professional experience", "b.tech", "cgpa",
    "tax invoice", "gstin", "total payable", "amount due", "bill to", "ship to", "salary slip",
    "payslip", "bank statement", "ifsc", "table of contents", "bibliography", "syllabus",
    "lecture notes", "team plan", "everyone owns", "person 1", "person 2", "fastapi",
    "streamlit", "lightgbm", "github", "pull request", "repository", "api endpoint",
    "system design", "tech stack", "privacy policy", "offer letter",
)

_SECONDARY_NON_BRIEF_CUES = (
    "resume", "education", "internship", "certifications", "technical skills", "invoice",
    "subtotal", "receipt", "purchase order", "team of", "sprint", "architecture", "assignment",
    "semester", "abstract", "references", "appendix", "milestone", "milestones", "deadline",
    "deliverables", "hackathon",
)


def _has_beauty_signal(low: str, words: list[str]) -> bool:
    if any(
        w in _BEAUTY_KEYWORDS or any(w.startswith(k) for k in _BEAUTY_KEYWORDS if len(k) >= 5)
        for w in words
    ):
        return True
    return any(re.search(rf"\b{re.escape(p)}\b", low) for p in _BEAUTY_PHRASES)

_CHITCHAT_WORDS = frozenset({
    "hi", "hii", "hiii", "hello", "helloo", "hey", "heyy", "hola", "namaste", "yo", "sup",
    "greetings", "good", "morning", "afternoon", "evening", "night", "how", "are", "you",
    "whats", "what", "up", "who", "can", "do", "help", "thanks", "thank", "thx", "ty",
    "ok", "okay", "k", "kk", "cool", "nice", "great", "fine", "bye", "goodbye", "see", "ya",
    "test", "testing", "check", "checking", "ping", "bro", "dude", "sir", "maam", "madam",
    "buddy", "friend", "there", "here", "please", "pls", "plz", "lol", "haha", "hmm",
    "uh", "um", "uhm", "nothing", "none", "nope", "yes", "yeah", "yep", "no", "nah",
    "start", "demo",
})

_OFF_DOMAIN_WORDS = frozenset({
    "tractor", "tractors", "car", "cars", "bike", "bikes", "scooter", "motorcycle", "truck",
    "automobile", "tyre", "tire", "laptop", "laptops", "smartphone", "smartphones", "iphone",
    "macbook", "gpu", "cpu", "headphones", "earbuds", "smartwatch", "television", "refrigerator",
    "fridge", "appliance", "software", "saas", "erp", "crm", "antivirus", "vpn", "blockchain",
    "crypto", "cryptocurrency", "bitcoin", "ethereum", "nft", "forex", "stock", "stocks",
    "loan", "loans", "insurance", "betting", "casino", "rummy", "apartment", "apartments",
    "villa", "property", "cement", "steel", "furniture", "mattress", "sofa", "pizza", "burger",
    "biryani", "restaurant", "cafe", "hotel", "flight", "airline", "coaching", "tuition",
    "edtech", "shoes", "sneakers", "jeans", "tshirt", "saree", "kurta", "treadmill", "collar",
    "collars", "pet", "dog", "cat", "coding", "python", "javascript", "homework", "essay",
    "joke", "poem", "weather", "news", "cricket", "football",
})

_KEYBOARD_MASH = frozenset({
    "asdf", "asdfg", "asdfgh", "asdfghjkl", "qwerty", "qwert", "zxcv", "zxcvb", "zxcvbn",
    "hjkl", "jkl", "foobar", "foo", "bar", "baz", "xyz", "abc", "abcd", "lorem", "ipsum",
    "blah", "blabla",
})

_MSG_CHITCHAT = (
    "Hi! Tell me your campaign goal to get started — for example: "
    "'We are launching a sunscreen for college students with ₹10 lakh.'"
)
_MSG_GIBBERISH = (
    "I couldn't recognize a campaign brief in that message. Try describing a beauty or personal-care "
    "product, audience, and budget (e.g., 'sunscreen for college students, ₹10 lakh')."
)
_MSG_BUDGET_ONLY = (
    "Got the budget! Please also tell me what beauty product or audience you want to promote "
    "(e.g., 'sunscreen for college students with ₹10 lakh')."
)
_MSG_OUT_OF_DOMAIN = (
    "Spend It Right is built specifically for Indian beauty & personal-care creator campaigns "
    "(skincare, makeup, haircare, fragrance, grooming). Try a beauty/personal-care product like "
    "sunscreen, lip tint, serum, or shampoo!"
)
_MSG_NON_BRIEF_DOC = (
    "This looks like a project plan, resume, invoice, or general document rather than a beauty "
    "campaign brief. Please enter or upload a campaign brief describing your beauty product, "
    "target audience, and budget."
)


def classify_goal_input(text: str) -> tuple[str, str]:
    """Deterministically reject greetings, gibberish, bare budgets, non-brief docs, and off-domain goals.

    Returns (status, guidance_message) where status is one of:
    'ok', 'chitchat', 'gibberish', 'budget_only', 'non_brief_doc', 'out_of_domain'.
    """
    raw = (text or "").strip()
    low = raw.lower()
    for hindi, english in _HINDI_UNITS:
        low = hindi.sub(" " + english + " ", low)

    has_budget = extract_budget(raw) is not None
    has_tier = _infer_creator_type(raw) is not None
    words = re.findall(r"[a-z]+", low)
    has_devanagari = bool(re.search(r"[\u0900-\u097f]", raw))
    has_beauty = _has_beauty_signal(low, words)

    if not words and not has_devanagari:
        return ("budget_only", _MSG_BUDGET_ONLY) if has_budget else ("gibberish", _MSG_GIBBERISH)

    if not has_budget and not has_tier and not has_beauty:
        if words and (all(w in _CHITCHAT_WORDS for w in words) or len("".join(words)) < 2):
            return ("chitchat", _MSG_CHITCHAT)
        if words and all(
            w in _KEYBOARD_MASH
            or re.fullmatch(r"(.)\1{2,}", w)
            or (len(w) >= 4 and not re.search(r"[aeiouy]", w))
            for w in words
        ):
            return ("gibberish", _MSG_GIBBERISH)

    if not has_beauty and not has_tier and not _has_specific_product_or_topic(raw):
        return ("budget_only", _MSG_BUDGET_ONLY) if has_budget else ("chitchat", _MSG_CHITCHAT)

    strong_hits = sum(1 for c in _STRONG_NON_BRIEF_CUES if re.search(rf"\b{re.escape(c)}\b", low))
    secondary_hits = sum(1 for c in _SECONDARY_NON_BRIEF_CUES if re.search(rf"\b{re.escape(c)}\b", low))
    if (
        strong_hits >= 2
        or (strong_hits >= 1 and (strong_hits + secondary_hits >= 2 or not has_beauty))
        or (secondary_hits >= 3 and "campaign brief" not in low)
    ):
        return ("non_brief_doc", _MSG_NON_BRIEF_DOC)

    if not has_beauty and any(w in _OFF_DOMAIN_WORDS for w in words):
        return ("out_of_domain", _MSG_OUT_OF_DOMAIN)

    return ("ok", "")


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
        low = (text or "").lower()
        words = re.findall(r"[a-z]+", low)
        has_beauty = _has_beauty_signal(low, words)
        has_tier = _infer_creator_type(text) is not None
        if len((text or "").strip()) > 400 or (not has_beauty and not has_tier):
            spec.is_valid_campaign = False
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