"""Thin wrapper around Gemini. Reads the key from config.py (never printed)."""
import os

from google import genai

try:
    import config  # git-ignored, holds the keys
except ImportError:
    config = None

MODEL = getattr(config, "GEMINI_MODEL", None) or os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_client = None


def _key() -> str:
    for name in ("GEMINI_API_KEY", "Gemini_API_KEY", "GEMINI_KEY", "gemini_api_key"):
        if config is not None and getattr(config, name, None):
            return getattr(config, name)
        if os.getenv(name):
            return os.environ[name]
    raise RuntimeError("No Gemini key found. Add GEMINI_API_KEY = '...' to config.py")


def client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(api_key=_key())
    return _client


def json_call(prompt: str, schema, system: str, temperature: float = 0.2):
    resp = client().models.generate_content(
        model=MODEL, contents=prompt,
        config={"system_instruction": system, "response_mime_type": "application/json",
                "response_schema": schema, "temperature": temperature},
    )
    return resp.parsed


def text_call(prompt: str, system: str, temperature: float = 0.4) -> str:
    resp = client().models.generate_content(
        model=MODEL, contents=prompt,
        config={"system_instruction": system, "temperature": temperature},
    )
    return (resp.text or "").strip()


def media_text_call(data_bytes: bytes, mime_type: str, prompt: str, system: str, temperature: float = 0.0) -> str:
    from google.genai import types

    part = types.Part.from_bytes(data=data_bytes, mime_type=mime_type)
    resp = client().models.generate_content(
        model=MODEL,
        contents=[part, prompt],
        config={"system_instruction": system, "temperature": temperature},
    )
    return (resp.text or "").strip()