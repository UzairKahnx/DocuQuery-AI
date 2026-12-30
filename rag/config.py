"""Central configuration for DocuQuery AI.

All paths are relative to the project root so the app works both locally and
on Streamlit Cloud. Secrets (API keys) are read from environment
variables only - they are never stored in this file or in the repository.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Knowledge base / persistence
DATA_DIR = Path(os.getenv("RAG_DATA_DIR", str(ROOT / "data")))
UPLOAD_DIR = DATA_DIR / "uploads"
CHROMA_DIR = Path(os.getenv("CHROMA_PERSIST_DIR", str(DATA_DIR / "chroma")))
SAMPLE_DIR = ROOT / "sample_documents"
BANNED_WORDS_FILE = Path(os.getenv("BANNED_WORDS_FILE", str(ROOT / "banned_words.txt")))

COLLECTION_NAME = os.getenv("CHROMA_COLLECTION", "docuquery_knowledge_base")

# Chunk + embed
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))       # characters (target 500-1000)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "120"))  # small overlap

# Retrieval
TOP_K = int(os.getenv("TOP_K", "8"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.25"))  # cosine similarity gate

# LLM - key comes from Streamlit Secrets / the UI / local environment
# Current 2026 model IDs (older llama-3.1-8b-instant and gemini-2.0-flash
# are retired for free/developer API keys).
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

def _writable(path: Path) -> bool:
    """Check whether a directory can actually be written to."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except Exception:
        return False


# Streamlit Cloud mounts the repo read-only. Use a writable temp directory for
# uploaded files when the project data directory cannot be written to.
if not _writable(DATA_DIR):
    import os
    import tempfile

    DATA_DIR = Path(tempfile.gettempdir()) / f"docuquery_data_{os.getpid()}"
    UPLOAD_DIR = DATA_DIR / "uploads"
    CHROMA_DIR = DATA_DIR / "chroma"

for _directory in (DATA_DIR, UPLOAD_DIR, CHROMA_DIR):
    try:
        _directory.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
