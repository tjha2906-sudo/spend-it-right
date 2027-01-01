"""Handles the manager pushing back: 'Why not C017?', 'Cut the budget to ₹6,00,000', 'Drop C022', ..."""
import re

from brain import explainer, llm, planner
from brain.contracts import PushIntent
from brain.goal_parser import extract_budget, parse_goal

SYSTEM = """Classify a brand manager's message about a creator campaign plan into one intent:
why_not   - asks why a creator was NOT picked ("why not C017?", "why not the biggest creator?")
why       - asks why a creator WAS picked or why the plan looks like this
change_budget - changes the budget ("cut to 6 lakh", "we now have ₹15,00,000")
exclude   - wants a creator removed ("drop C022", "no C010")
include   - wants a creator added
change_goal - corrects the goal, audience, topics or creator size ("target gym-goers", "only micro creators")
approve   - approves the plan
question  - anything else
Return the creator code (like C017) if one is mentioned."""

# Match real creator codes (C017, c17, C-7, C 007, creator C 7) without matching e.g. "vitamin C 30 days".
_CODE_PAT = r"(?:(?<!vitamin\s)(?<!vit\s)\bc(?:-?(\d{1,3})|\s+(0\d{1,2}))\b|\bcreator\s+c\s+(\d{1,3})\b)"
_CODE = re.compile(_CODE_PAT, re.I)

_EXCL_OP_RE = re.compile(r"\b(?:drop|remove|exclude|without)\s+" + _CODE_PAT, re.I)
_INCL_OP_RE = re.compile(r"\b(?:add|include|force)\s+" + _CODE_PAT, re.I)


def _code_from_match(m: re.Match) -> str:
    digits = next(g for g in m.groups() if g is not None)
    return f"C{int(digits):03d}"


def _extract_creator_ops(msg: str) -> tuple[list[str], list[str]]:
    to_exclude = [_code_from_match(m) for m in _EXCL_OP_RE.finditer(msg)]
    to_include = [_code_from_match(m) for m in _INCL_OP_RE.finditer(msg)]
    return to_exclude, to_include


def _resolve_new_budget(msg: str, current_budget: int) -> int | None:
    amount = extract_budget(msg)
    if amount is None:
        return None
    m = msg.lower()
    if re.search(r"\b(?:cut|reduce|decrease|lower|trim|slash)\b[^.!?\n]*?\bby\b", m):
        return current_budget - abs(amount)
    if re.search(r"\b(?:increase|raise|boost|bump|expand)\b[^.!?\n]*?\bby\b", m):
        return current_budget + abs(amount)
    return amount


def _apply_creator_ops(s, to_exclude: list[str], to_include: list[str]) -> tuple[list[str], list[str]]:
    applied: list[str] = []
    errors: list[str] = []
    if s.cand is None:
        return applied, errors
    for cid in to_exclude:
        if cid not in s.cand.index:
            errors.append(f"Creator {cid} was not found in this campaign's creator pool.")
            continue
        s.exclude.add(cid)
        s.include.discard(cid)
        applied.append(f"excluded {cid}")
    for cid in to_include:
        if cid in to_exclude:
            continue
        if cid not in s.cand.index:
            errors.append(f"Creator {cid} was not found in this campaign's creator pool.")
            continue
        price = int(s.cand.at[cid, "price"])
        if price > s.budget:
            errors.append(
                f"Cannot add {cid}: one post costs {explainer.rupees(price)} (simulated), "
                f"which exceeds the current budget of {explainer.rupees(s.budget)}."
            )
            continue
        s.include.add(cid)
        s.exclude.discard(cid)
        applied.append(f"included {cid}")
    return applied, errors


def _classify(msg: str) -> PushIntent:
    try:
        it: PushIntent = llm.json_call(msg, PushIntent, SYSTEM, temperature=0)
        if it is None:
            raise ValueError("Empty PushIntent")
    except Exception:
        m = msg.lower()
        if re.search(r"\bwhy\s+not\b", m):
            it = PushIntent(intent="why_not")
        elif any(w in m for w in ("only micro", "only mid", "only macro", "target ", "change goal", "change topic", "switch to")):
            it = PushIntent(intent="change_goal")
        elif extract_budget(msg) is not None and re.search(
            r"\b(?:budget|cut|lakh|lakhs|lac|lacs|crore|crores|cr|rs|inr|increase|reduce|spend)\b|₹|लाख|करो",
            m,
        ):
            it = PushIntent(intent="change_budget")
        elif re.search(r"\b(?:drop|remove|exclude|without)\b", m):
            it = PushIntent(intent="exclude")
        elif re.search(r"\b(?:add|include)\b", m):
            it = PushIntent(intent="include")
        elif re.search(r"\b(?:approve|approved|looks\s+good)\b", m) and not re.search(
            r"\b(?:not|don'?t|cannot|can'?t|never|no|reject)\b", m
        ):
            it = PushIntent(intent="approve")
        elif re.search(r"\bwhy\b", m):
            it = PushIntent(intent="why")
        else:
            it = PushIntent(intent="question")
    code = _CODE.search(msg)
    if code:
        it.creator_id = _code_from_match(code)
    return it


_CHAT_GREETINGS = frozenset({"hi", "hii", "hello", "hey", "namaste", "thanks", "thank you", "thx", "ok", "okay", "bye"})


def handle(sid: str, msg: str) -> dict:
    s = planner.SESSIONS[sid]
    cleaned = re.sub(r"[^a-z\s]", "", (msg or "").lower()).strip()
    if not (msg or "").strip() or cleaned in _CHAT_GREETINGS:
        return {
            "intent": "question",
            "answer": (
                "Ask me anything about this plan — for example: 'Why not the most followed?', "
                "'Cut budget to ₹6 lakh', 'Drop C035', 'Only micro creators', or 'Approve'."
            ),
            "needs_input": True,
        }
    it = _classify(msg)
    old = s.plan
    s.history.append({"manager": msg, "intent": it.intent})

    if it.intent == "change_budget":
        amount = _resolve_new_budget(msg, s.budget)
        if amount is None:
            return {"intent": it.intent, "answer": "What should the new budget be?", "needs_input": True}
        if amount <= 0:
            return {"intent": it.intent, "answer": "Budget must be greater than ₹0. Please provide a positive budget.", "needs_input": False}
        s.budget = amount
        to_exclude, to_include = _extract_creator_ops(msg)
        applied, errors = _apply_creator_ops(s, to_exclude, to_include)
        task = f"The manager changed the budget to {amount}."
        if applied:
            task += " Also " + ", ".join(applied) + "."
        task += " Explain what changed and what was cut."
        res = _replan(s, old, it, task)
        if errors:
            res["answer"] = res["answer"] + " " + " ".join(errors)
        return res

    if it.intent in ("exclude", "include"):
        if not it.creator_id:
            return {"intent": it.intent, "answer": "Which creator? Please use their code, e.g. C017.", "needs_input": True}
        if s.cand is None or it.creator_id not in s.cand.index:
            return {"intent": it.intent, "plan": s.plan,
                    "answer": f"Creator {it.creator_id} was not found in this campaign's creator pool.",
                    "needs_input": True}
        if it.intent == "include":
            price = int(s.cand.at[it.creator_id, "price"])
            if price > s.budget:
                return {
                    "intent": it.intent,
                    "plan": s.plan,
                    "answer": (
                        f"Cannot add {it.creator_id}: one post costs {explainer.rupees(price)} (simulated), "
                        f"which exceeds the current budget of {explainer.rupees(s.budget)}."
                    ),
                    "needs_input": False,
                }
            s.include.add(it.creator_id)
            s.exclude.discard(it.creator_id)
        else:
            s.exclude.add(it.creator_id)
            s.include.discard(it.creator_id)

        # Apply any secondary compound operations in the same message
        to_exclude, to_include = _extract_creator_ops(msg)
        if it.intent == "exclude":
            to_exclude = [c for c in to_exclude if c != it.creator_id]
        else:
            to_include = [c for c in to_include if c != it.creator_id]
        applied, errors = _apply_creator_ops(s, to_exclude, to_include)

        if re.search(r"\b(?:budget|cut|reduce|increase)\b", msg, re.I):
            new_budget = _resolve_new_budget(msg, s.budget)
            if new_budget is not None:
                if new_budget > 0:
                    s.budget = new_budget
                    applied.append(f"updated budget to {explainer.rupees(new_budget)}")
                else:
                    errors.append("Budget must be greater than ₹0.")

        task = f"The manager asked to {it.intent} {it.creator_id}."
        if applied:
            task += " Also " + ", ".join(applied) + "."
        task += " Explain the effect on the plan."
        res = _replan(s, old, it, task)

        # If a forced include still could not fit in the remaining budget, drop it and report explicitly
        if it.intent == "include" and it.creator_id in s.include:
            picked = {l["creator_id"] for l in res["plan"]["lines"]}
            if it.creator_id not in picked:
                s.include.discard(it.creator_id)
                res["plan"] = planner.make_plan(s)
                res["diff"] = planner.diff(old, res["plan"])
                price = int(s.cand.at[it.creator_id, "price"])
                errors.append(
                    f"Could not add {it.creator_id}: one post costs {explainer.rupees(price)} (simulated), "
                    "which does not fit in the remaining budget."
                )

        if errors:
            res["answer"] = res["answer"] + " " + " ".join(errors)
        return res

    if it.intent == "change_goal":
        new_budget = _resolve_new_budget(msg, s.budget)
        if new_budget is not None:
            if new_budget <= 0:
                return {"intent": it.intent, "plan": s.plan,
                        "answer": "Budget must be greater than ₹0. Please provide a positive budget.",
                        "needs_input": False}
            s.budget = new_budget
        s.goal_text = s.goal_text + "\nManager correction: " + msg
        goal, _ = parse_goal(s.goal_text)
        s.goal = goal
        planner.refresh_agents(s)
        return _replan(s, old, it, "The manager corrected the goal. Explain how the plan changed.")

    if it.intent == "why_not":
        cid = it.creator_id
        if not cid and any(w in msg.lower() for w in ("biggest", "most followed", "most-followed", "famous", "largest", "top")):
            cid = old["biggest_creator_not_picked"][0]["creator_id"] if old["biggest_creator_not_picked"] else None
        card = planner.creator_card(s, cid) if cid else None
        if not card:
            return {"intent": it.intent, "answer": "Which creator do you mean? Please use their code, e.g. C017.",
                    "needs_input": True}
        weakest = min(old["lines"], key=lambda l: l["spend_inr"] / max(l["expected_views_likely"], 1) * -1) if old["lines"] else None
        weakest_card = planner.creator_card(s, weakest["creator_id"]) if weakest else None
        facts = {"asked_about": card, "weakest_creator_we_did_pick": weakest_card,
                 "price_label": old["labels"]["prices"]}
        fb = (f"{cid} is not in the plan because: {card['why_not'] or card['status_reason']}. "
              f"They are expected to get {card['expected_views_per_1000_inr']} views per ₹1,000 (simulated price), "
              f"versus {weakest_card['expected_views_per_1000_inr'] if weakest_card else 'n/a'} for {weakest['creator_id'] if weakest else '-'}, "
              "the weakest creator we did pick. Say 'add " + cid + "' to force them in.")
        if card["posts_in_plan"] > 0:
            fb = f"{cid} is already in the plan with {card['posts_in_plan']} post(s)."
        exp = explainer.explain(
            f"Manager asked: '{msg}'. Explain why this creator is or isn't in the plan, comparing with the weakest "
            "creator we picked, and say what would have to change for them to get in. Offer to add them.", facts, fb)
        return {"intent": it.intent, "creator": card, "answer": exp["text"], "explanation_meta": exp}

    if it.intent == "approve":
        if not s.plan or not s.plan.get("lines"):
            return {
                "intent": it.intent,
                "plan": s.plan,
                "answer": "Cannot approve an empty plan (0 creators selected). Increase the budget or adjust constraints first.",
                "needs_input": True,
            }
        s.approved = True
        s.plan["approved"] = True
        return {"intent": it.intent, "plan": s.plan,
                "answer": "Plan approved. Before paying, manually check any creator marked 'cautious'."}

    card = planner.creator_card(s, it.creator_id) if it.creator_id else None
    facts = {"plan": _slim(old), "creator": card}
    exp = explainer.explain(f"Manager asked: '{msg}'. Answer using the plan facts.", facts,
                            explainer.plan_template(old))
    return {"intent": it.intent, "answer": exp["text"], "creator": card, "explanation_meta": exp}


def _replan(s, old, it, task) -> dict:
    s.approved = False
    new = planner.make_plan(s)
    d = planner.diff(old, new)
    facts = {"diff": d, "new_plan": _slim(new)}
    fb = (f"Updated. Budget {explainer.rupees(d['budget_after_inr'])}; likely views went from "
          f"{d['likely_views_before']:,} to {d['likely_views_after']:,}. "
          f"{len(d['changes'])} creator(s) changed.")
    exp = explainer.explain(task, facts, fb)
    return {"intent": it.intent, "plan": new, "diff": d, "answer": exp["text"], "explanation_meta": exp}


def _slim(plan: dict) -> dict:
    keep = ("budget_inr", "spent_inr", "left_inr", "totals", "conflicts", "given_up", "risks", "labels", "trends")
    out = {k: plan[k] for k in keep}
    out["lines"] = [{k: l[k] for k in ("creator_id", "posts", "spend_inr", "expected_views_low",
                                       "expected_views_likely", "expected_views_high", "topic", "topic_trend",
                                       "topic_posts", "status")} for l in plan["lines"]]
    return out
