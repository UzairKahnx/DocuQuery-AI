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

# Chat messages are rendered inside a real Streamlit container with a fixed
# height. That gives a native scrollbar: older messages scroll up and the newest
# answer appears at the bottom. (st.container(height=...) needs Streamlit >=1.37.)
CHAT_HEIGHT = 520

EXAMPLES = [
    "How many days of annual leave does an employee get?",
    "What is the maximum length of the probationary period?",
    "How is overtime on a public holiday paid?",
    "Where are the fire extinguishers and first-aid kits?",
]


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


st.set_page_config(page_title="HR Policy RAG Assistant", page_icon="📚", layout="wide")
st.title("HR Policy RAG Assistant")
st.markdown(
    "Ask questions about HR policies for small and medium-sized enterprises. "
    "Answers come **only** from the documents in the knowledge base and cite "
    "their source. The **HR Manual** is loaded for you on first visit, so you "
    "can start asking right away - or add your own PDF/Word files below."
)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.retrieved = []
    st.session_state.kb_table = []
    st.session_state.kb_status = ""
    st.session_state.bootstrapped = False

# Load the bundled HR Manual automatically on the first visit.
if not st.session_state.bootstrapped:
    load_samples()

left, right = st.columns([1, 2], gap="large")

with left:
    st.subheader("1. Knowledge base")
    st.caption("The bundled HR Manual and samples are ready to query.")

    uploads = st.file_uploader(
        "Add your own documents (PDF / DOCX / TXT / MD / CSV)",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        help="Uploaded files are indexed into the RAG so you can ask questions about them.",
    )
    if st.button("Add to knowledge base", type="primary", use_container_width=True):
        if not uploads:
            st.warning("Choose at least one file first.")
        else:
            ingest_uploads(uploads)
            st.rerun()

    st.markdown("**What's in the knowledge base**")
    show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))
    with st.expander("Indexing status"):
        st.text(st.session_state.kb_status)

with right:
    st.subheader("2. Ask a question")
    st.caption("Try: " + " · ".join(f"`{question}`" for question in EXAMPLES[:2]))

    # Real scrollable area: older messages scroll up, newest stays at bottom.
    with st.container(height=CHAT_HEIGHT):
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    scroll_chat_to_bottom()

    question = st.chat_input("Ask a question about the HR documents")
    if question:
        history, hits, status = pipeline.respond(question, st.session_state.messages)
        st.session_state.messages = history
        st.session_state.retrieved = hits
        st.session_state.chat_status = clean_status(status)
        st.rerun()

    if "chat_status" in st.session_state:
        st.caption(st.session_state.chat_status)

    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.retrieved = []
        st.session_state.pop("chat_status", None)
        st.rerun()

    with st.expander("Retrieved source snippets (similarity >= 0.30)", expanded=True):
        show_table(pd.DataFrame(st.session_state.retrieved, columns=RETRIEVED_COLUMNS))

st.markdown(
    "---\n"
    "Questions and answers are screened against `banned_words.txt`. "
    "The LLM API key is stored in Streamlit Secrets, never in the code."
)
