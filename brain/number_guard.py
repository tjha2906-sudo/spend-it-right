"""Checks that every number the language model writes exists in the facts we gave it.

A number may be written (a) exactly, or (b) with a unit that is applied to a fact: `250k`, `2.5 lakh`,
`1.2 crore`, `7.3M`, `34%`.  A bare number is never allowed to stand for a scaled fact, so `1,000` is
NOT accepted when the fact is `1,000,000` (previously every fact was whitelisted divided by 1e3/1e5/1e6/1e7).
"""
import json
import re

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_CODE = re.compile(r"\bC\d{3}\b", re.I)
# number, optional unit. Units must not be followed by a letter ("5 months", "3 creators" carry no unit).
_TOKEN = re.compile(
    r"(?P<num>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s?(?P<unit>%|(?:crores?|cr|lakhs?|lacs?|l|thousand|k|million|mn|m|billion|bn|b)(?![A-Za-z])))?",
    re.I,
)
_SCALE = {
    "k": 1e3, "thousand": 1e3,
    "l": 1e5, "lakh": 1e5, "lakhs": 1e5, "lac": 1e5, "lacs": 1e5,
    "cr": 1e7, "crore": 1e7, "crores": 1e7,
    "m": 1e6, "mn": 1e6, "million": 1e6,
    "b": 1e9, "bn": 1e9, "billion": 1e9,
}
_EPS = 1e-9


def _norm(s: str) -> float:
    return float(s.replace(",", "").rstrip("."))


def allowed_numbers(facts) -> set[float]:
    """Every number literally present in the facts (non-negative; signs are handled by the caller)."""
    text = json.dumps(facts, default=str, ensure_ascii=False)
    nums: set[float] = set()
    for x in _NUM.findall(text):
        try:
            nums.add(_norm(x))
        except ValueError:
            pass
    return nums


def _decimals(raw: str) -> int:
    return len(raw.split(".", 1)[1]) if "." in raw else 0


def _equivalent(v: float, d: int, pool, allow_int_round: bool = False) -> bool:
    """v (shown with d decimals) equals some pool value; with d>=1 (or allow_int_round) rounded display counts."""
    for n in pool:
        if abs(n - v) < _EPS:
            return True
        if d >= 1 and abs(round(n, d) - v) < _EPS:
            return True
        if allow_int_round and d == 0 and abs(n) >= 1.0 and abs(round(n) - v) < _EPS:
            return True
    return False


def find_invented(answer: str, facts) -> list[str]:
    nums = allowed_numbers(facts)
    pct_pool = {abs(n) * 100 for n in nums if abs(n) <= 5} | nums
    bad: list[str] = []
    facts_text = json.dumps(facts, default=str, ensure_ascii=False)
    allowed_codes = {c.upper() for c in _CODE.findall(facts_text)}
    for code in _CODE.findall(answer):
        if code.upper() not in allowed_codes:
            bad.append(code)

    for m in _TOKEN.finditer(answer):
        raw = m.group("num")
        try:
            v = _norm(raw)
        except ValueError:
            continue
        d = _decimals(raw.rstrip(",").rstrip("."))
        unit = (m.group("unit") or "").lower()
        shown = m.group(0).rstrip(", ")

        if unit == "%":
            if v <= 10 or _equivalent(v, d, pct_pool, allow_int_round=True):
                continue
            bad.append(shown)
        elif unit:
            scale = _SCALE[unit]
            if scale == 1e3 and abs(v - 1) < _EPS:
                continue  # "per 1k views" / "per 1 thousand" is a unit of measure, not a claim
            if _equivalent(v, d, {n / scale for n in nums}, allow_int_round=True):
                continue
            bad.append(shown)
        else:
            if v <= 10 or _equivalent(v, d, nums, allow_int_round=False):
                continue
            bad.append(shown)
    return bad
