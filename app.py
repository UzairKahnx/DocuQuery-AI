"""Compatibility entry point for Streamlit Cloud.

The live app is configured with ``app.py`` as its main module. This shim simply
executes the real UI (``streamlit_app.py``) so no logic is duplicated. If you
prefer, set the Streamlit Cloud main file path directly to ``streamlit_app.py``.
"""

from __future__ import annotations

from pathlib import Path

_source = Path(__file__).with_name("streamlit_app.py").read_text(encoding="utf-8")
exec(compile(_source, "streamlit_app.py", "exec"))
