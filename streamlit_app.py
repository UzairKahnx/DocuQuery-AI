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
# Professional theme for both light and dark mode.
# Uses CSS custom properties with JavaScript runtime detection, plus solid
# fallback values so the UI never looks broken.
THEME_CSS = """
<style>
:root {
    --dq-line:        rgba(15,23,42,0.12);
    --dq-bubble:      #ffffff;
    --dq-bubble-user: #eef2ff;
    --dq-text:        #0f172a;
    --dq-accent:      #4f46e5;
}
[data-theme="dark"],
body.dark {
    --dq-line:        rgba(255,255,255,0.16);
    --dq-bubble:      rgba(255,255,255,0.05);
    --dq-bubble-user: rgba(99,102,241,0.18);
    --dq-text:        #f1f5f9;
    --dq-accent:      #818cf8;
}

/* Header band - professional indigo/slate gradient, sticky at top. */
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

/* Chat bubbles - clean, readable in both themes. */
div[data-testid="stChatMessage"] {
    border-radius: 0.9rem;
    padding: 0.7rem 1rem;
    margin: 0.5rem 0;
    border: 1px solid var(--dq-line);
    background: var(--dq-bubble);
    color: var(--dq-text);
}
div[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--dq-bubble-user);
    border-color: var(--dq-accent);
}

/* Sidebar - use Streamlit's default theme background, add our callout card. */
section[data-testid="stSidebar"] .dq-upload {
    border: 1px dashed var(--dq-accent);
    border-radius: 0.8rem;
    padding: 0.75rem 0.85rem;
    margin: 0.4rem 0 0.8rem;
    background: var(--dq-bubble-user);
    color: var(--dq-text);
    font-size: 0.86rem;
}
.dq-upload b { font-size: 0.92rem; color: var(--dq-text); }

/* Buttons */
.stButton > button {
    border-radius: 0.55rem;
    font-weight: 600;
    border: 1px solid var(--dq-line);
    background: var(--dq-bubble);
    color: var(--dq-text);
}
.stButton > button[kind="primary"] {
    background: var(--dq-accent);
    color: #ffffff;
    border: none;
}

/* Chat input area */
.stChatInputContainer {
    padding-top: 0.5rem;
}

/* Ensure the main app area doesn't have conflicting backgrounds */
.stApp {
    background: var(--dq-bubble);
}
</style>
"""

HEADER_HTML = """
<div class="dq-header">
  <h1>DocuQuery AI</h1>
  <p>Ask questions about any document you upload. Upload one or more files and
     get cited answers from across all of them.</p>
</div>
"""


def inject_theme_vars() -> None:
    """Set theme-aware CSS variables from Streamlit's active theme at runtime."""
    st_html(
        """
        <script>
        (function () {
            function getRoot(d) { return d.documentElement; }
            function isDark(d) {
                var root = getRoot(d);
                if (root.getAttribute('data-theme') === 'dark') return true;
                if (d.body && d.body.classList.contains('dark')) return true;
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
                var docs = [window.parent.document, document];
                docs.forEach(function(d) {
                    var root = getRoot(d);
                    var dark = isDark(d);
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
                });
            }
            apply();
            setTimeout(apply, 50);
            setTimeout(apply, 400);
            setTimeout(apply, 1000);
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
    try:
        with st.spinner(
            "Indexing the bundled sample documents - this may take a minute..."
        ):
            vectordb.clear_knowledge_base()
            table, status = pipeline.bootstrap_status()
        st.session_state.kb_table = table
        st.session_state.kb_status = clean_status(status)
        st.session_state.bootstrapped = True
        st.session_state.messages = []
        st.session_state.retrieved = []
        st.session_state.pop("chat_status", None)
        st.success(f"✅ Loaded {len(table)} document(s) into the knowledge base.")
    except Exception as exc:
        st.error(f"❌ Failed to load demo documents: {exc}")
        st.session_state.kb_table = []
        st.session_state.kb_status = "Error loading samples"
        st.session_state.bootstrapped = True


def ingest_uploads(uploads) -> None:
    """Replace the knowledge base with only the uploaded file(s)."""
    paths = []
    for upload in uploads:
        safe_name = Path(upload.name).name
        destination = UPLOAD_DIR / safe_name
        destination.write_bytes(upload.getbuffer())
        paths.append(str(destination))
    status, table = pipeline.ingest_uploaded(paths, replace=False)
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
    st.session_state.bootstrapped = True
if "llm_api_key" not in st.session_state:
    st.session_state.llm_api_key = ""
if "llm_provider" not in st.session_state:
    st.session_state.llm_provider = "groq"

# ---------------------------------------------------------------------------
# Sidebar: knowledge base / document management
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Knowledge base")
    st.markdown(
        '<div class="dq-upload"><b>Add documents</b><br>'
        "Choose one or more PDF, Word, TXT, MD or CSV files and press "
        "<b>Add documents</b>. The assistant can answer across all loaded "
        "documents at once.</div>",
        unsafe_allow_html=True,
    )
    uploads = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    if st.button("Add documents", type="primary", use_container_width=True):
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

    # -----------------------------------------------------------------------
    # LLM Configuration - professional API key input
    # -----------------------------------------------------------------------
    st.subheader("LLM Configuration")
    st.markdown(
        '<div class="dq-upload"><b>Add your LLM API key</b><br>'
        "Enter a Groq or Gemini API key to get generated, cited answers. "
        "Without a key, the app runs in offline extractive mode.</div>",
        unsafe_allow_html=True,
    )
    llm_provider = st.selectbox(
        "LLM Provider",
        options=["groq", "gemini"],
        index=0 if st.session_state.llm_provider == "groq" else 1,
        help="Groq: fast Llama models. Gemini: Google's generative AI.",
    )
    llm_api_key = st.text_input(
        "API Key",
        type="password",
        value=st.session_state.llm_api_key,
        placeholder="gsk_... or AIza...",
        help="Your API key is stored only in this session and never written to disk.",
    )
    col_apply, col_clear = st.columns(2)
    with col_apply:
        if st.button("Apply", use_container_width=True):
            st.session_state.llm_api_key = llm_api_key.strip()
            st.session_state.llm_provider = llm_provider
            st.success("API key saved for this session.")
            st.rerun()
    with col_clear:
        if st.button("Clear", use_container_width=True):
            st.session_state.llm_api_key = ""
            st.session_state.llm_provider = "groq"
            st.info("API key cleared. Running in offline mode.")
            st.rerun()

    # Show current status
    if st.session_state.llm_api_key:
        masked = st.session_state.llm_api_key[:4] + "…" + st.session_state.llm_api_key[-4:]
        st.caption(f"✅ {st.session_state.llm_provider.upper()} key configured: {masked}")
    else:
        st.caption("⚠️ No API key — running in offline extractive mode.")

    st.divider()
    st.subheader("Loaded documents")
    if st.session_state.kb_table:
        show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))
    else:
        st.info("No documents loaded yet. Add files above to start asking questions.")
    with st.expander("Indexing details"):
        st.text(st.session_state.kb_status or "No indexing activity yet.")

# ---------------------------------------------------------------------------
# Main: ChatGPT-style conversation
# ---------------------------------------------------------------------------
st.subheader("Conversation")
st.caption("Try: " + " · ".join(f"`{q}`" for q in EXAMPLES[:2]))

if not st.session_state.messages:
    st.info("Ask a question above. Upload documents first, or ask me about DocuQuery AI itself.")
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask a question about the loaded document…")
if question:
    history, hits, status = pipeline.respond(
        question,
        st.session_state.messages,
        api_key=st.session_state.llm_api_key or None,
        provider=st.session_state.llm_provider,
    )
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
