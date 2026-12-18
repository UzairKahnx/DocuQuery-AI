"""Streamlit entry point for the HR SME RAG assistant.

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

from rag import pipeline  # noqa: E402
from rag.config import UPLOAD_DIR  # noqa: E402

KB_COLUMNS = ["Source file", "Type", "Pages / rows / sections", "Chunks"]
RETRIEVED_COLUMNS = ["Source file", "Location", "Similarity", "Chunk text"]

CHAT_HEIGHT = 600

EXAMPLES = [
    "How many days of annual leave does an employee get?",
    "What is the maximum length of the probationary period?",
    "How is overtime on a public holiday paid?",
    "Where are the fire extinguishers and first-aid kits?",
]

# --- Theme-agnostic professional styling ------------------------------------
# Uses Streamlit's own theme variables so the UI is fully readable in BOTH
# light and dark mode. No hardcoded light-only backgrounds or text colours.
THEME_CSS = """
<style>
.hr-header {
    padding: 1.15rem 1.5rem 1rem;
    border-radius: 0 0 1rem 1rem;
    background: linear-gradient(120deg, #0f172a 0%, #312e81 55%, #4f46e5 100%);
    color: #ffffff;
    margin-bottom: 1rem;
    box-shadow: 0 6px 18px rgba(15,23,42,0.18);
}
.hr-header h1 { margin: 0; font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em; color: #ffffff; }
.hr-header p  { margin: 0.4rem 0 0; font-size: 0.86rem; color: #c7d2fe; }

/* Rounded chat bubbles that inherit Streamlit's theme text colour. */
div[data-testid="stChatMessage"] {
    border-radius: 0.9rem;
    padding: 0.6rem 0.9rem;
    margin: 0.45rem 0;
    border: 1px solid var(--hr-line);
    background: var(--hr-bubble);
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--hr-bubble-user);
    border-color: var(--hr-accent);
}

/* Sidebar upload callout - uses theme-aware translucent surfaces. */
.hr-upload {
    border: 1px dashed var(--hr-accent);
    border-radius: 0.8rem;
    padding: 0.75rem 0.85rem;
    margin: 0.4rem 0 0.8rem;
    background: var(--hr-bubble-user);
    font-size: 0.86rem;
}
.hr-upload b { font-size: 0.92rem; }

.stButton > button { border-radius: 0.55rem; font-weight: 600; }
</style>
"""

HEADER_HTML = """
<div class="hr-header">
  <h1>HR Policy Assistant</h1>
  <p>Ask questions about HR policies for small and medium-sized enterprises.
     Answers come only from the documents in the knowledge base and cite their source.</p>
</div>
"""


def inject_theme_vars() -> None:
    """Set theme-aware CSS variables from Streamlit's active theme at runtime."""
    st_html(
        """
        <script>
        (function () {
            function apply() {
                var root = window.parent.document.documentElement;
                var dark = root.getAttribute('data-theme') === 'dark';
                var cs = window.parent.getComputedStyle(root);
                var accent = cs.getPropertyValue('--primary-color').trim() || '#6366f1';
                var text   = cs.getPropertyValue('--text-color').trim() || '#262730';
                var bg     = cs.getPropertyValue('--background-color').trim() || '#ffffff';
                var line   = dark ? 'rgba(255,255,255,0.12)' : 'rgba(15,23,42,0.12)';
                var bubble = dark ? 'rgba(255,255,255,0.04)' : '#ffffff';
                var user   = dark ? 'rgba(99,102,241,0.16)'  : '#eef2ff';
                root.style.setProperty('--hr-line', line);
                root.style.setProperty('--hr-bubble', bubble);
                root.style.setProperty('--hr-bubble-user', user);
                root.style.setProperty('--hr-accent', accent);
            }
            apply();
            if (window.parent.MutationObserver) {
                new window.parent.MutationObserver(apply).observe(
                    window.parent.document.documentElement,
                    { attributes: true, attributeFilter: ['data-theme'] }
                );
            }
        })();
        </script>
        """,
        height=0,
    )


def scroll_chat_to_bottom() -> None:
    """Pin the scrollable chat container to its newest message after a rerun."""
    st_html(
        """
        <div id="hr-chat-anchor"></div>
        <script>
        (function () {
            function scrollDown() {
                var anchor = window.parent.document.getElementById('hr-chat-anchor');
                if (!anchor) return;
                var node = anchor;
                while (node) {
                    if (node.scrollHeight > node.clientHeight + 4 &&
                        /auto|scroll/.test(window.parent.getComputedStyle(node).overflowY)) {
                        node.scrollTop = node.scrollHeight;
                        return;
                    }
                    node = node.parentElement;
                }
            }
            scrollDown();
            window.parent.requestAnimationFrame(scrollDown);
            setTimeout(scrollDown, 60);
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
    """Index the bundled sample documents (including the HR Manual)."""
    with st.spinner(
        "Indexing the bundled HR Manual and sample documents - the first run "
        "downloads the embedding model and can take a few minutes..."
    ):
        table, status = pipeline.bootstrap_status()
    st.session_state.kb_table = table
    st.session_state.kb_status = clean_status(status)
    st.session_state.bootstrapped = True


def ingest_uploads(uploads) -> None:
    """Save the selected files to disk and add them to the RAG index."""
    paths = []
    for upload in uploads:
        safe_name = Path(upload.name).name
        destination = UPLOAD_DIR / safe_name
        destination.write_bytes(upload.getbuffer())
        paths.append(str(destination))
    status, table = pipeline.ingest_uploaded(paths)
    st.session_state.kb_table = table
    st.session_state.kb_status = clean_status(status)
    st.session_state.bootstrapped = True


st.set_page_config(page_title="HR Policy Assistant", page_icon="📚", layout="wide")
inject_theme_vars()
st.markdown(THEME_CSS, unsafe_allow_html=True)
st.markdown(HEADER_HTML, unsafe_allow_html=True)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.kb_table = []
    st.session_state.kb_status = ""
    st.session_state.bootstrapped = False

# Load the bundled HR Manual automatically on the first visit.
if not st.session_state.bootstrapped:
    load_samples()

# ---------------------------------------------------------------------------
# Sidebar: knowledge base / document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Knowledge base")
    st.markdown(
        '<div class="hr-upload"><b>Add your documents</b><br>'
        "Upload a PDF, Word, TXT, MD or CSV file, then press the button below "
        "to make it searchable in the chat.</div>",
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if st.button("Add to knowledge base", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one file first.")
        else:
            ingest_uploads(uploads)
            st.rerun()

    st.divider()
    st.subheader("Indexed documents")
    if st.session_state.kb_table:
        show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))
    else:
        st.info("No documents yet. Upload a file above to get started.")
    with st.expander("Indexing details"):
        st.text(st.session_state.kb_status or "No indexing activity yet.")

# ---------------------------------------------------------------------------
# Main: ChatGPT-style conversation
# ---------------------------------------------------------------------------
st.subheader("Conversation")
st.caption("Try: " + " · ".join(f"`{q}`" for q in EXAMPLES[:2]))

with st.container(height=CHAT_HEIGHT):
    if not st.session_state.messages:
        st.info("Ask a question above to get started. Answers are drawn only from the indexed HR documents and include source citations.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
scroll_chat_to_bottom()

question = st.chat_input("Ask a question about the HR documents…")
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
