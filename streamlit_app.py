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
    "OPENAI_API_KEY",
    "LLM_PROVIDER",
    "GROQ_MODEL",
    "GEMINI_MODEL",
    "OPENAI_MODEL",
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

# --- Professional, theme-safe styling ---------------------------------------
# Only style our own custom header and callout cards. All native Streamlit
# widgets (buttons, chat bubbles, inputs, dataframe, sidebar) keep their
# built-in theme-aware colours so they are always visible in both modes.
THEME_CSS = """
<style>
/* Header band - self-contained dark gradient with explicit white text.
   Sticky at the top so it stays visible while scrolling. */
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

/* Callout card: translucent neutral surface; inherits Streamlit's text color
   so it is automatically readable in both light and dark mode. */
.dq-upload {
    border: 1px dashed rgba(99,102,241,0.7);
    border-radius: 0.8rem;
    padding: 0.75rem 0.85rem;
    margin: 0.4rem 0 0.8rem;
    background: rgba(127,127,127,0.08);
    font-size: 0.86rem;
}
.dq-upload b { font-size: 0.92rem; }

/* Gentle rounding on buttons without touching their theme colours. */
.stButton > button { border-radius: 0.55rem; font-weight: 600; }

/* Top active-documents bar: prominent but clean, right under the sticky header.
   Inherits Streamlit's text colour so it works in light and dark mode. */
.dq-filebar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 0.55rem;
    padding: 0.7rem 0.95rem;
    border-radius: 0.8rem;
    background: linear-gradient(100deg, rgba(79,70,229,0.10), rgba(127,127,127,0.07));
    border: 1px solid rgba(99,102,241,0.28);
    box-shadow: 0 2px 10px rgba(15,23,42,0.05);
    margin: 0 0 1rem;
}
.dq-filebar-title {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.02em;
    margin-right: 0.25rem;
    opacity: 0.9;
}
.dq-dot {
    width: 0.5rem;
    height: 0.5rem;
    border-radius: 50%;
    background: #22c55e;
    box-shadow: 0 0 0 3px rgba(34,197,94,0.2);
    flex: none;
}
.dq-dot.idle { background: #94a3b8; box-shadow: 0 0 0 3px rgba(148,163,184,0.2); }
.dq-filepill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    max-width: 100%;
    padding: 0.32rem 0.65rem;
    border-radius: 0.5rem;
    background: rgba(127,127,127,0.12);
    border: 1px solid rgba(127,127,127,0.22);
    font-size: 0.8rem;
    font-weight: 500;
    overflow: hidden;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.dq-filepill:hover {
    transform: translateY(-1px);
    box-shadow: 0 3px 8px rgba(15,23,42,0.12);
}
.dq-filepill .dq-name {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 240px;
}
.dq-badge {
    display: inline-block;
    flex: none;
    font-size: 0.62rem;
    font-weight: 800;
    letter-spacing: 0.05em;
    padding: 0.1rem 0.36rem;
    border-radius: 0.3rem;
    color: #ffffff;
    background: linear-gradient(135deg, #4f46e5, #6366f1);
}
.dq-filebar-empty { font-size: 0.82rem; opacity: 0.72; }
.dq-filebar-count {
    margin-left: auto;
    font-size: 0.75rem;
    font-weight: 600;
    opacity: 0.75;
    white-space: nowrap;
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


def scroll_to_latest() -> None:
    """Scroll the page to the newest message after every answer.

    Injects a tiny script via components.html (changing its HTML comment with
    the message count forces re-execution). Scrolls the parent window to the
    bottom so the latest answer is always in view.
    """
    count = len(st.session_state.messages)
    st_html(
        f"<!-- scroll-{count} -->"
        """
        <script>
        (function () {
            function scrollToBottom() {
                try {
                    var win = window.parent;
                    var doc = win.document;
                    // Scroll the host page and any scrollable app container.
                    win.scrollTo(0, doc.body.scrollHeight);
                    if (doc.documentElement) {
                        doc.documentElement.scrollTop = doc.documentElement.scrollHeight;
                    }
                    var app = doc.querySelector('[data-testid="stAppViewContainer"]');
                    if (app) { app.scrollTop = app.scrollHeight; }
                    var main = doc.querySelector('.main');
                    if (main) { main.scrollTop = main.scrollHeight; }
                    // Also scroll the last chat message into view as fallback.
                    var msgs = doc.querySelectorAll('[data-testid="stChatMessage"]');
                    if (msgs.length) {
                        msgs[msgs.length - 1].scrollIntoView({block: 'end'});
                    }
                } catch (e) {}
            }
            scrollToBottom();
            [50, 150, 350, 700, 1200].forEach(function (d) {
                setTimeout(scrollToBottom, d);
            });
            // Re-scroll if Streamlit finishes updating the DOM after our script.
            if (window.parent.MutationObserver && doc.body) {
                var seen = 0;
                var observer = new window.parent.MutationObserver(function () {
                    seen++;
                    scrollToBottom();
                    if (seen > 6) observer.disconnect();
                });
                observer.observe(doc.body, {childList: true, subtree: true});
                setTimeout(function () { observer.disconnect(); }, 2500);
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


def _esc(text: str) -> str:
    """Escape text for safe HTML embedding."""
    import html

    return html.escape(str(text))


def file_bar(rows: list[list[str]]) -> None:
    """Render the prominent top bar of active document chips."""
    if not rows:
        st.markdown(
            '<div class="dq-filebar">'
            '<span class="dq-filebar-title"><span class="dq-dot idle"></span>'
            "Active documents</span>"
            '<span class="dq-filebar-empty">No files loaded — upload from the sidebar to begin</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        return
    pills = []
    for row in rows:
        name, ext = _esc(row[0]), _esc(row[1])
        pills.append(
            f'<span class="dq-filepill">'
            f'<span class="dq-badge">{ext}</span>'
            f'<span class="dq-name" title="{name}">{name}</span>'
            f"</span>"
        )
    count = len(rows)
    label = "file" if count == 1 else "files"
    st.markdown(
        '<div class="dq-filebar">'
        '<span class="dq-filebar-title"><span class="dq-dot"></span>'
        "Active documents</span>"
        + "".join(pills)
        + f'<span class="dq-filebar-count">{count} {label}</span>'
        + "</div>",
        unsafe_allow_html=True,
    )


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
        "Enter an OpenAI, Groq or Gemini API key to get generated, cited answers. "
        "Without a key, the app runs in offline extractive mode.</div>",
        unsafe_allow_html=True,
    )
    providers = ["groq", "gemini", "openai"]
    llm_provider = st.selectbox(
        "LLM Provider",
        options=providers,
        index=providers.index(st.session_state.llm_provider)
        if st.session_state.llm_provider in providers
        else 0,
        format_func=lambda p: {"groq": "Groq", "gemini": "Google Gemini", "openai": "OpenAI"}[p],
        help="OpenAI (GPT), Groq (fast), or Gemini (Google).",
    )
    _placeholders = {
        "groq": "gsk_...",
        "gemini": "AIza...",
        "openai": "sk-...",
    }
    llm_api_key = st.text_input(
        "API Key",
        type="password",
        value=st.session_state.llm_api_key,
        placeholder=_placeholders[llm_provider],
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
    with st.expander("Document details & indexing"):
        if st.session_state.kb_table:
            show_table(pd.DataFrame(st.session_state.kb_table, columns=KB_COLUMNS))
        else:
            st.caption("No documents loaded yet.")
        st.text(st.session_state.kb_status or "No indexing activity yet.")

# ---------------------------------------------------------------------------
# Main: Active documents bar (top) + ChatGPT-style conversation
# ---------------------------------------------------------------------------
file_bar(st.session_state.kb_table)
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

# Auto-scroll to the newest answer after the whole page has rendered.
if st.session_state.messages:
    scroll_to_latest()
