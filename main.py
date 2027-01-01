"""FastAPI backend for the interface (Person 4)."""
import os
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from brain import explainer, inputs, planner, pushback
from brain.goal_parser import classify_goal_input, parse_goal

app = FastAPI(title="Spend It Right - Brain & Planner")
# The Streamlit UI calls this API server-side, so browsers need no cross-origin access by default.
# Override with CORS_ALLOW_ORIGINS="https://a.example,https://b.example" if a browser client is added.
_ORIGINS = [o.strip() for o in os.getenv("CORS_ALLOW_ORIGINS", "http://localhost:8501,http://127.0.0.1:8501").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_ORIGINS, allow_methods=["*"], allow_headers=["*"])


class PlanRequest(BaseModel):
    goal_text: str = Field(max_length=10_000)
    budget_inr: Optional[int] = None


class ChatRequest(BaseModel):
    session_id: str = Field(max_length=128)
    message: str = Field(max_length=4_000)


@app.get("/health")
def health():
    return {"ok": True}


@app.post("/plan")
def plan(req: PlanRequest):
    if not req.goal_text or not req.goal_text.strip():
        raise HTTPException(422, "goal_text must not be empty.")
    status, guidance = classify_goal_input(req.goal_text)
    if status != "ok":
        missing = "domain" if status == "out_of_domain" else "goal"
        return {"needs_input": True, "missing": missing, "question": guidance, "goal": None}
    goal, used_llm = parse_goal(req.goal_text)
    if not goal.is_valid_campaign:
        question = (
            "Tell me your campaign goal to get started — for example: 'We are launching a sunscreen for college students with ₹10 lakh.'"
            if used_llm
            else (
                "Could not recognize a valid beauty campaign brief in that input. "
                "Please enter a concise brief describing your beauty product, target audience, and budget "
                "(e.g., 'sunscreen for college students with ₹10 lakh')."
            )
        )
        return {
            "needs_input": True,
            "missing": "goal",
            "question": question,
            "goal": None,
        }
    if not goal.is_beauty_domain:
        return {
            "needs_input": True,
            "missing": "domain",
            "question": (
                "Spend It Right is built specifically for Indian beauty & personal-care creator campaigns "
                "(skincare, makeup, haircare, fragrance, grooming). Try a beauty/personal-care product like "
                "sunscreen, lip tint, serum, or shampoo!"
            ),
            "goal": None,
        }
    budget = req.budget_inr if req.budget_inr is not None else goal.budget_inr
    if budget is None:
        return {"needs_input": True, "missing": "budget", "question": "What budget should I plan with?", "goal": goal.model_dump()}
    if budget <= 0:
        raise HTTPException(422, "budget_inr must be greater than 0.")
    goal.budget_inr = budget
    sid, s = planner.new_session(req.goal_text, goal, budget)
    p = planner.make_plan(s)
    exp = explainer.explain(
        "Present this first plan to the manager: who to back and how much, expected views with the range, "
        "how any agent disagreement was settled, what we gave up, and what could prove the plan wrong.",
        pushback._slim(p), explainer.plan_template(p))
    return {"session_id": sid, "needs_input": False, "goal_parsed_by": "gemini" if used_llm else "fallback",
            "plan": p, "explanation": exp["text"], "explanation_meta": exp}


@app.post("/chat")
def chat(req: ChatRequest):
    if req.session_id not in planner.SESSIONS:
        raise HTTPException(404, "Unknown session. Create a plan first.")
    return pushback.handle(req.session_id, req.message)


@app.get("/creator/{session_id}/{creator_id}")
def creator(session_id: str, creator_id: str):
    s = planner.SESSIONS.get(session_id)
    card = planner.creator_card(s, creator_id.upper()) if s else None
    if not card:
        raise HTTPException(404, "Unknown session or creator")
    return card


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = inputs.transcribe_audio(raw, file.content_type, file.filename or "")
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(503, f"Voice transcription unavailable: {type(e).__name__}")
    return {"text": text, "filename": file.filename or "audio.wav"}


@app.post("/import-brief")
async def import_brief(file: UploadFile = File(...)):
    raw = await file.read()
    try:
        text = inputs.extract_brief_text(raw, file.filename or "")
    except ValueError as e:
        raise HTTPException(422, str(e))
    except Exception as e:
        raise HTTPException(503, f"Could not extract brief text: {type(e).__name__}")
    status, guidance = classify_goal_input(text)
    if status in ("non_brief_doc", "out_of_domain", "gibberish", "chitchat"):
        raise HTTPException(422, guidance)
    return {"text": text, "filename": file.filename or "brief.txt", "chars": len(text)}