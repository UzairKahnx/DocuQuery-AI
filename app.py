"""Dual entry point: Gradio on Hugging Face Spaces, Streamlit on Streamlit Cloud.

- ``python app.py`` (HF Space) -> launches the Gradio UI on port 7860.
- ``streamlit run app.py``    -> renders the Streamlit UI in the runner's own
  script context (we execute the source in place; a plain import does not
  render under Streamlit).
"""

from __future__ import annotations

import sys
from pathlib import Path

_in_streamlit = "streamlit" in sys.modules or (
    bool(sys.argv) and Path(sys.argv[0]).name.lower().startswith("streamlit")
)

if _in_streamlit:
    _source = Path(__file__).with_name("streamlit_app.py").read_text(encoding="utf-8")
    exec(compile(_source, "streamlit_app.py", "exec"))
else:
    import gradio as gr

    from gradio_app import demo

    if __name__ == "__main__":
        demo.launch(
            server_name="0.0.0.0",
            server_port=7860,
            theme=gr.themes.Soft(),
            show_error=True,
        )
