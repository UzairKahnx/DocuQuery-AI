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
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIMILARITY = float(os.getenv("MIN_SIMILARITY", "0.30"))  # cosine similarity gate

# LLM - key comes from Streamlit Secrets / local environment
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

for _directory in (DATA_DIR, UPLOAD_DIR, CHROMA_DIR):
    _directory.mkdir(parents=True, exist_ok=True)
