"""Streamlit Community Cloud entrypoint (runs the FastAPI backend in-process)."""
import os
import runpy
from pathlib import Path

os.environ.setdefault("EMBEDDED_BACKEND", "1")
runpy.run_path(str(Path(__file__).resolve().parent / "ui" / "app.py"), run_name="__main__")
