"""Streamlit entry point for DocuQuery AI.

Set the Streamlit Cloud app's main file to ``streamlit_app.py``.

API keys are read from Streamlit Secrets and copied into environment variables
before the pipeline is imported; no key is written into the code or repo.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from streamlit.components.v1 import html as st_html

# --- Secrets -> environment (must happen before importing rag.config) -------
for _key in (
    "GROQ_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "LLM_PROVIDER",
    "GROQ_MODEL",
    "GEMINI_MODEL",
):
    try:
        if _key in st.secrets and not os.getenv(_key):
            os.environ[_key] = str(st.secrets[_key])
    except Exception:
        pass  # no secrets configured locally - offline mode will be used

from rag import pipeline, vectordb  # noqa: E402
from rag.config import UPLOAD_DIR  # noqa: E402

KB_COLUMNS = ["Source file", "Type", "Pages / rows / sections", "Chunks"]
RETRIEVED_COLUMNS = ["Source file", "Location", "Similarity", "Chunk text"]

EXAMPLES = [
    "Summarise the key points of the document.",
    "What are the main policies described in this file?",
    "What benefits are mentioned in the document?",
    "List the important rules and who they apply to.",
]

# --- Theme-agnostic professional styling ------------------------------------
# Uses Streamlit's own theme variables so the UI is fully readable in BOTH
# light and dark mode. No hardcoded light-only backgrounds or text colours.
THEME_CSS = """
<style>
.dq-header {
    padding: 1.15rem 1.5rem 1rem;
    border-radius: 0 0 1rem 1rem;
    background: linear-gradient(120deg, #0f172a 0%, #312e81 55%, #4f46e5 100%);
    color: #ffffff;
    margin-bottom: 1rem;
    box-shadow: 0 6px 18px rgba(15,23,42,0.18);
    position: sticky;
    top: 0;
    z-index: 50;
}
.dq-header h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; color: #ffffff; }
.dq-header p  { margin: 0.4rem 0 0; font-size: 0.86rem; color: #c7d2fe; }

/* Rounded chat bubbles with an explicit, theme-aware text colour. */
div[data-testid="stChatMessage"] {
    border-radius: 0.9rem;
    padding: 0.6rem 0.9rem;
    margin: 0.45rem 0;
    border: 1px solid var(--dq-line, rgba(127,127,127,0.25));
    background: var(--dq-bubble, transparent);
    color: var(--dq-text, inherit);
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--dq-bubble-user, rgba(99,102,241,0.12));
    border-color: var(--dq-accent, #6366f1);
}

/* Sidebar upload callout - solid surface with guaranteed-readable text. */
.dq-upload {
    border: 1px dashed var(--dq-accent, #6366f1);
    border-radius: 0.8rem;
    padding: 0.75rem 0.85rem;
    margin: 0.4rem 0 0.8rem;
    background: var(--dq-bubble-user, rgba(99,102,241,0.12));
    color: var(--dq-text, inherit);
    font-size: 0.86rem;
}
.dq-upload b { font-size: 0.92rem; color: var(--dq-text, inherit); }

.stButton > button { border-radius: 0.55rem; font-weight: 600; }
</style>
"""

HEADER_HTML = """
<div class="dq-header">
  <h1>DocuQuery AI</h1>
  <p>Ask questions about any document you upload. Answers come only from the file
     currently in the knowledge base and cite their source.</p>
</div>
"""


def inject_theme_vars() -> None:
    """Set theme-aware CSS variables from Streamlit's active theme at runtime."""
    st_html(
        """
        <script>
        (function () {
            function isDark() {
                var d = window.parent.document;
                var root = d.documentElement;
                if (root.getAttribute('data-theme') === 'dark') return true;
                if (d.body && d.body.classList.contains('dark')) return true;
                // Fall back to measuring the actual app background colour.
                var app = d.querySelector('.stApp');
                var bg = app ? window.parent.getComputedStyle(app).backgroundColor : '';
                var m = bg.match(/\\d+/g);
                if (m && m.length >= 3) {
                    var lum = (parseInt(m[0]) + parseInt(m[1]) + parseInt(m[2])) / 3;
                    return lum < 128;
                }
                return false;
            }
            function apply() {
                var root = window.parent.document.documentElement;
                var dark = isDark();
                var line   = dark ? 'rgba(255,255,255,0.16)' : 'rgba(15,23,42,0.12)';
                var bubble = dark ? 'rgba(255,255,255,0.05)' : '#ffffff';
                var user   = dark ? 'rgba(99,102,241,0.18)'  : '#eef2ff';
                var text   = dark ? '#f1f5f9' : '#0f172a';
                var accent = dark ? '#818cf8' : '#4f46e5';
                root.style.setProperty('--dq-line', line);
                root.style.setProperty('--dq-bubble', bubble);
                root.style.setProperty('--dq-bubble-user', user);
                root.style.setProperty('--dq-text', text);
                root.style.setProperty('--dq-accent', accent);
            }
            apply();
            setTimeout(apply, 50);
            setTimeout(apply, 400);
            if (window.parent.MutationObserver) {
                new window.parent.MutationObserver(apply).observe(
                    window.parent.document.documentElement,
                    { attributes: true, attributeFilter: ['data-theme', 'class'] }
                );
            }
        })();
        </script>
        """,
        height=0,
    )


def clean_status(status: str) -> str:
    """Strip the lightweight HTML tags the pipeline uses for line breaks."""
    status = re.sub(r"<br\s*/?>", "\n", status)
    return re.sub(r"<[^>]+>", "", status)


def show_table(data: pd.DataFrame) -> None:
    """Use the modern `width` argument where available, fall back gracefully."""
    try:
        st.dataframe(data, hide_index=True, width="stretch")
    except TypeError:  # Streamlit < 1.52
        st.dataframe(data, hide_index=True, use_container_width=True)


def load_samples() -> None:
    """Index the bundled demo documents."""
    with st.spinner(
        "Indexing the bundled sample documents - the first run downloads the "
        "embedding model and can take a few minutes..."
    ):
        vectordb.clear_knowledge_base()
        table, status = pipeline.bootstrap_status()
    st.session_state.kb_table = table
    st.session_state.kb_status = clean_status(status)
    st.session_state.bootstrapped = True
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.pop("chat_status", None)


def ingest_uploads(uploads) -> None:
    """Replace the knowledge base with only the uploaded file(s)."""
    paths = []
    for upload in uploads:
        safe_name = Path(upload.name).name
        destination = UPLOAD_DIR / safe_name
        destination.write_bytes(upload.getbuffer())
        paths.append(str(destination))
    status, table = pipeline.ingest_uploaded(paths, replace=True)
    st.session_state.kb_table = table
    st.session_state.kb_status = clean_status(status)
    st.session_state.bootstrapped = True
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.pop("chat_status", None)


st.set_page_config(page_title="DocuQuery AI", page_icon="📄", layout="wide")
inject_theme_vars()
st.markdown(THEME_CSS, unsafe_allow_html=True)
st.markdown(HEADER_HTML, unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.kb_table = []
    st.session_state.kb_status = ""
    st.session_state.bootstrapped = False

# Load the bundled demo documents automatically on the first visit.
if not st.session_state.bootstrapped:
    load_samples()

# ---------------------------------------------------------------------------
# Sidebar: knowledge base / document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Knowledge base")
    st.markdown(
        '<div class="dq-upload"><b>Upload a document</b><br>'
        "Choose a PDF, Word, TXT, MD or CSV file and press <b>Load document</b>. "
        "This replaces the current document — the assistant will only know "
        "about the file you just uploaded.</div>",
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if st.button("Load document", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one file first.")
        else:
            ingest_uploads(uploads)
            st.rerun()

    st.caption("Want the demo content back? Reload the bundled sample documents.")
    if st.button("Load demo documents", use_container_width=True):
        load_samples()
        st.rerun()

    st.divider()
    st.subheader("Current document")
    if st.session_state.kb_table:
        show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))
    else:
        st.info("No document loaded. Upload a file above to get started.")
    with st.expander("Indexing details"):
        st.text(st.session_state.kb_status or "No indexing activity yet.")

# ---------------------------------------------------------------------------
# Main: ChatGPT-style conversation
# ---------------------------------------------------------------------------
st.subheader("Conversation")
st.caption("Try: " + " · ".join(f"`{q}`" for q in EXAMPLES[:2]))

if not st.session_state.messages:
    st.info("Ask a question above to get started. Answers are drawn only from the document currently loaded in the knowledge base and include source citations.")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the loaded document…")
if question:
    history, hits, status = pipeline.respond(question, st.session_state.messages)
    st.session_state.messages = history
    st.session_state.retrieved = hits
    st.session_state.chat_status = clean_status(status)
    st.rerun()

# Keep a subtle note only when the assistant could not find an answer.
last_status = st.session_state.get("chat_status", "")
if last_status and "No chunk passed" in last_status:
    st.caption("ℹ️ No matching passage was found in the documents. Try rephrasing your question.")

action_col, _ = st.columns([1, 4])
with action_col:
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.retrieved = []
        st.session_state.pop("chat_status", None)
        st.rerun()
