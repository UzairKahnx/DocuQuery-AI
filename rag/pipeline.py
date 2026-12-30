"""Glue code used by the Streamlit UI (no UI imports in the core pipeline)."""

from __future__ import annotations

import shutil
from pathlib import Path

from . import llm, retrieval, safety, vectordb
from .config import SAMPLE_DIR, UPLOAD_DIR

# Conversational messages that should never trigger document retrieval.
_SMALL_TALK = {
    "hi", "hello", "hey", "yo", "thanks", "thank you", "ok", "okay",
    "what?", "what", "hmm", "yes", "no", "bye", "goodbye", "hi!",
    "hello!", "hey!", "thank you!", "thanks!", "ok!", "cool", "great",
    "what's up", "whats up", "sup", "how are you", "how r you",
    "what are you doing", "what r you doing", "what are you up to",
    "good morning", "good afternoon", "good evening", "nice", "awesome",
}

# Questions about the assistant itself are answered directly, never by
# searching uploaded documents (which would produce "I don't know").
_IDENTITY_PHRASES = (
    "your name", "who are you", "who you are", "what are you", "who created you",
    "who built you", "who made you", "what is your name", "about yourself",
    "tell me about you", "what can you do", "what do you do",
    "how do you work", "how do you help", "why were you built",
    "what is docuquery", "your purpose", "who developed you",
)


def _is_small_talk(question: str) -> bool:
    q = question.strip().lower().rstrip("!?., ")
    return q in _SMALL_TALK or any(phrase in q for phrase in (
        "what's up", "whats up", "what are you doing", "how are you",
    ))


def _is_identity_question(question: str) -> bool:
    q = question.strip().lower()
    return any(phrase in q for phrase in _IDENTITY_PHRASES)

def bootstrap_status() -> tuple[list[list[str]], str]:
    """Load the bundled sample documents on first launch, then show the KB."""
    messages = []
    if vectordb.total_chunks() == 0:
        samples = sorted(
            path
            for path in SAMPLE_DIR.iterdir()
            if path.is_file() and path.suffix.lower() in {".pdf", ".docx", ".txt", ".md", ".csv"}
        )
        for path in samples:
            try:
                messages.append(vectordb.ingest_file(path)["message"])
            except Exception as exc:
                messages.append(f"❌ {path.name}: {exc}")
    status = (
        "<br>".join(f"• {message}" for message in messages)
        if messages
        else "Knowledge base ready. Upload a file or ask a question."
    )
    status += f"<br><b>Total chunks:</b> {vectordb.total_chunks()}"
    return vectordb.knowledge_base_table(), status


def _local_upload_path(upload) -> Path:
    """Copy an uploaded file into the app's upload dir, keeping its file name."""
    if hasattr(upload, "path") and upload.path:
        source = Path(upload.path)
        original_name = getattr(upload, "orig_name", None) or source.name
    else:
        source = Path(str(upload))
        original_name = source.name
    destination = UPLOAD_DIR / Path(original_name).name
    if source.resolve() != destination.resolve():
        shutil.copyfile(source, destination)
    return destination


def ingest_uploaded(
    uploads, replace: bool = False
) -> tuple[str, list[list[str]]]:
    """Ingest one or more uploaded files.

    Accepts local file paths (Streamlit writes uploads to disk first). A file
    already stored at its destination is not copied onto itself.

    When ``replace`` is True the existing knowledge base is cleared first, so
    only the uploaded file(s) remain and the assistant no longer has access to
    any previously indexed documents.
    """
    if not uploads:
        return "Please choose a PDF, DOCX, TXT/MD or CSV file first.", vectordb.knowledge_base_table()

    if replace:
        vectordb.clear_knowledge_base()

    uploads = uploads if isinstance(uploads, (list, tuple)) else [uploads]
    messages = []
    if replace:
        messages.append("Cleared the previous knowledge base.")
    for upload in uploads:
        try:
            path = _local_upload_path(upload)
            result = vectordb.ingest_file(path)
            icon = {"ingested": "✅", "skipped": "↩️", "empty": "⚠️"}.get(
                result["status"], "•"
            )
            messages.append(f"{icon} {result['message']}")
        except Exception as exc:
            messages.append(f"❌ Could not ingest file: {exc}")

    status = "<br>".join(messages)
    status += f"<br><b>Total chunks:</b> {vectordb.total_chunks()}"
    return status, vectordb.knowledge_base_table()


def retrieved_table(hits: list[dict]) -> list[list[str]]:
    rows = []
    for hit in hits:
        text = " ".join(hit["text"].split())
        if len(text) > 600:
            text = text[:597] + "..."
        rows.append(
            [
                hit["source"],
                hit["location"],
                f"{hit['similarity']:.2f}",
                text,
            ]
        )
    return rows


def respond(
    question: str,
    history: list[dict] | None,
    api_key: str | None = None,
    provider: str | None = None,
) -> tuple[list[dict], list[list[str]], str]:
    """Handle one chat turn: safety -> retrieval -> LLM -> safety -> history.

    ``api_key`` is the user-provided LLM API key. ``provider`` is the preferred
    LLM provider ("groq" or "gemini").
    """
    history = list(history or [])
    question = (question or "").strip()
    if not question:
        return history, [], "Type a question to get started."

    history.append({"role": "user", "content": question})

    # 1) Screen the user's question before doing any work.
    answer, safety_status = safety.screen(question)
    if safety_status:
        history.append({"role": "assistant", "content": answer})
        return history, [], "🚫 " + safety_status

    # 2) Small talk / identity questions never trigger document retrieval.
    if _is_small_talk(question):
        reply = llm.greeting_response(question)
        history.append({"role": "assistant", "content": reply})
        return history, [], "Ready to help."
    if _is_identity_question(question):
        reply = llm.identity_response(question)
        history.append({"role": "assistant", "content": reply})
        return history, [], "About DocuQuery AI."

    # Know whether any documents are loaded at all (for about-mode routing).
    documents_loaded = vectordb.total_chunks() > 0

    # Retrieve the top-k most similar chunks ONLY when documents are loaded.
    hits = retrieval.retrieve(question) if documents_loaded else []
    table = retrieved_table(hits)

    # 3) Generate a grounded, cited answer with the LLM.
    generated, mode = llm.answer(
        question,
        hits,
        history=history,
        documents_loaded=documents_loaded,
        api_key=api_key,
        provider=provider,
    )

    # 4) Screen the generated answer before showing it.
    answer, safety_status = safety.screen(question, generated)
    if safety_status:
        history.append({"role": "assistant", "content": answer})
        return history, table, "🚫 " + safety_status

    history.append({"role": "assistant", "content": answer})
    shown_mode = (
        mode if mode.startswith("llm:")
        else ("offline extractive (API key failed)" if api_key else "offline extractive")
    )
    if hits:
        status = f"✅ Answered from {len(hits)} passage(s) · {shown_mode}"
    else:
        status = "ℹ️ Answering about DocuQuery AI itself (no document loaded)."
    return history, table, status
