"""Audio transcription (voice mode) and campaign brief file extraction (.txt, .md, .docx, .pdf)."""
import io
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from brain import llm

MAX_AUDIO_BYTES = 10 * 1024 * 1024
MAX_BRIEF_BYTES = 5 * 1024 * 1024
MAX_TEXT_CHARS = 10_000

ALLOWED_AUDIO_MIMES = {
    "audio/wav",
    "audio/x-wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/webm",
    "audio/ogg",
    "audio/mp4",
    "audio/m4a",
    "audio/aac",
    "audio/flac",
}

_AUDIO_EXT_MIME = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".mp4": "audio/mp4",
}

ALLOWED_BRIEF_EXTS = {".txt", ".md", ".docx", ".pdf"}

_TRANSCRIBE_SYSTEM = (
    "Transcribe the speaker verbatim into clean plain text (English or Hinglish as spoken). "
    "Preserve exact numbers, currency values (e.g. ₹10 lakh, 6L, ₹50,000), and creator codes "
    "(e.g. C017, C035). Output ONLY the transcript text with no extra commentary."
)

_PDF_SYSTEM = (
    "Extract the plain text campaign brief faithfully. Preserve all budgets, numbers, product details, "
    "and target audience. Output ONLY the extracted text without inventing or changing numbers."
)


def _normalize_audio_mime(mime_type: str | None, filename: str) -> str:
    cleaned = (mime_type or "").split(";", 1)[0].strip().lower()
    if cleaned in ("", "application/octet-stream"):
        ext = Path(filename or "").suffix.lower()
        cleaned = _AUDIO_EXT_MIME.get(ext, "audio/wav" if ext == "" else "")
    if cleaned not in ALLOWED_AUDIO_MIMES:
        raise ValueError("Unsupported audio format.")
    return cleaned


def transcribe_audio(audio_bytes: bytes, mime_type: str | None = None, filename: str = "") -> str:
    """Transcribe spoken campaign instructions using Gemini multimodal input."""
    if not audio_bytes:
        raise ValueError("Audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise ValueError("Audio file exceeds 10 MB limit.")
    norm_mime = _normalize_audio_mime(mime_type, filename)
    text = llm.media_text_call(
        audio_bytes,
        norm_mime,
        prompt="Transcribe this spoken campaign instruction accurately.",
        system=_TRANSCRIBE_SYSTEM,
        temperature=0.0,
    )
    text = (text or "").strip()
    if not text:
        raise ValueError("Could not detect any speech in the audio.")
    return text[:MAX_TEXT_CHARS]


def _extract_docx_text(file_bytes: bytes) -> str:
    ns_p = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}p"
    ns_t = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}t"
    try:
        with zipfile.ZipFile(io.BytesIO(file_bytes)) as zf:
            xml_bytes = zf.read("word/document.xml")
        root = ET.fromstring(xml_bytes)
    except (zipfile.BadZipFile, KeyError, ET.ParseError) as e:
        raise ValueError("Invalid or corrupted .docx file.") from e

    paragraphs: list[str] = []
    for p_elem in root.iter(ns_p):
        parts = [t_elem.text for t_elem in p_elem.iter(ns_t) if t_elem.text]
        line = "".join(parts).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def extract_brief_text(file_bytes: bytes, filename: str) -> str:
    """Extract plain text from an uploaded campaign brief (.txt, .md, .docx, .pdf)."""
    if not file_bytes:
        raise ValueError("Uploaded file is empty.")
    if len(file_bytes) > MAX_BRIEF_BYTES:
        raise ValueError("Uploaded file exceeds 5 MB limit.")
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_BRIEF_EXTS:
        raise ValueError("Unsupported file type. Upload a .txt, .md, .docx, or .pdf brief.")

    if ext in (".txt", ".md"):
        try:
            text = file_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = file_bytes.decode("latin-1", errors="replace")
    elif ext == ".docx":
        text = _extract_docx_text(file_bytes)
    else:  # .pdf
        text = llm.media_text_call(
            file_bytes,
            "application/pdf",
            prompt="Extract the campaign brief text from this PDF verbatim.",
            system=_PDF_SYSTEM,
            temperature=0.0,
        )

    text = (text or "").strip()
    if not text:
        raise ValueError("No readable text found in the uploaded file.")
    return text[:MAX_TEXT_CHARS]
