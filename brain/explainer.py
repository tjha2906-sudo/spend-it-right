"""Turns plan facts into plain words with Gemini, then checks no number was invented."""
import json

from brain import llm
from brain.number_guard import find_invented

SYSTEM = """You are a sharp, friendly campaign planner talking to a non-technical brand manager.
Write in plain English, short sentences, no jargon, no markdown headings. Max ~150 words unless asked.
STRICT RULES:
- Use ONLY numbers that appear in FACTS. Never calculate, estimate or round to new numbers.
  Write rupees in Indian format (e.g. ₹1,00,000). Views can be written as given.
- Double-check zeros in Indian format: 100000 = ₹1,00,000 (1 lakh), 1000000 = ₹10,00,000 (10 lakh), 10000000 = ₹1,00,00,000 (1 crore). Never add or drop a zero.
- When you mention a price, say it is simulated.
- Be honest about uncertainty: mention the low-to-high range and when an estimate rests on few posts.
- Flags from the auditor mean 'worth checking', never 'fake' or 'fraud'.
- Refer to creators only by their codes (C001 etc.).
"""


def explain(task: str, facts: dict, fallback: str) -> dict:
    prompt = f"TASK: {task}\n\nFACTS (JSON):\n{json.dumps(facts, default=str, ensure_ascii=False)}"
    status = "gemini unavailable"
    for attempt in range(2):
        try:
            text = llm.text_call(prompt, SYSTEM)
        except Exception as e:
            print("Explainer fell back to template:", type(e).__name__, e)
            break
        if not text or not str(text).strip():  # safety block / empty candidate must never pass as an answer
            status = "gemini returned an empty answer"
            prompt += "\n\nYour previous answer was empty. Write the answer using only numbers from FACTS."
            continue
        bad = find_invented(text, facts)
        if not bad:
            return {"text": text, "source": "gemini", "number_check": "passed"}
        status = f"gemini answer rejected (invented: {bad})"
        prompt += (f"\n\nYour previous answer used numbers not in FACTS: {bad}. "
                   "Rewrite it using only numbers from FACTS.")
    return {"text": fallback, "source": "template", "number_check": status}


def rupees(n: int) -> str:
    if n is None or n != n:  # NaN / missing
        return "n/a"
    n_int = int(round(n))
    neg = n_int < 0
    s = str(abs(n_int))
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        s = ",".join(parts) + "," + tail
    return ("-₹" if neg else "₹") + s


def plan_template(plan: dict) -> str:
    if not plan["lines"]:
        return (
            f"Plan for {rupees(plan['budget_inr'])}: 0 creators fit within this budget "
            f"(spending {rupees(plan['spent_inr'])}, simulated prices). "
            "Minimum simulated rate is ₹5,000 per post with a 30% single-creator cap, "
            "so at least ₹17,000 is needed to book one creator."
        )
    t = plan["totals"]
    top = ", ".join(f"{l['creator_id']} ({l['posts']} post{'s' if l['posts'] > 1 else ''}, {rupees(l['spend_inr'])})"
                    for l in plan["lines"][:5])
    return (f"Plan for {rupees(plan['budget_inr'])}: back {t['creators']} creators for {t['posts']} posts, "
            f"spending {rupees(plan['spent_inr'])} (simulated prices). Biggest bets: {top}. "
            f"Expected views: about {t['expected_views_likely']:,} likely, between {t['expected_views_low']:,} "
            f"and {t['expected_views_high']:,}. " + (plan["risks"][0] if plan["risks"] else ""))