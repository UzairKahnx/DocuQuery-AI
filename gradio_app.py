"""Gradio UI for the HR SME RAG assistant.

Launched through app.py when run directly or on a Hugging Face Space. When
Streamlit Cloud executes app.py as its main file, app.py imports streamlit_app
instead, so this module (and its second HTTP server) is never started there.
"""

from __future__ import annotations

import gradio as gr

from rag import pipeline

KB_COLUMNS = ["Source file", "Type", "Pages / rows / sections", "Chunks"]
RETRIEVED_COLUMNS = ["#", "Source file", "Location", "Similarity", "Chunk text"]

SAMPLE_QUESTIONS = [
    "How many days of annual leave does an employee get?",
    "What is the maximum length of the probationary period?",
    "How is overtime on a public holiday paid?",
    "Where are the fire extinguishers and first-aid kits?",
]


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="HR Policy RAG Assistant") as demo:
        gr.Markdown(
            "# HR Policy RAG Assistant\n"
            "Ask questions about HR policies for small and medium-sized enterprises. "
            "Answers come **only** from the documents in the knowledge base below; "
            "every answer cites its source. "
            "Supported uploads: **PDF, DOCX, TXT/MD and CSV**."
        )

        with gr.Row():
            with gr.Column(scale=1, min_width=330):
                gr.Markdown("## 1. Knowledge base")
                gr.Markdown(
                    "Upload your own files, then press **Ingest**. "
                    "The bundled sample documents are loaded automatically on first launch. "
                    "Re-uploading the same file adds no duplicates."
                )
                upload = gr.File(
                    label="Upload documents (PDF / DOCX / TXT / MD / CSV)",
                    file_types=[".pdf", ".docx", ".txt", ".md", ".csv"],
                    file_count="multiple",
                    type="filepath",
                )
                ingest_button = gr.Button("Ingest", variant="primary")
                ingest_status = gr.Markdown(value="Starting up...", show_label=False)

                gr.Markdown("### What's in the knowledge base")
                kb_table = gr.Dataframe(
                    headers=KB_COLUMNS,
                    interactive=False,
                    label="Knowledge base contents",
                    wrap=True,
                    column_widths=[210, 55, 110, 70],
                )

            with gr.Column(scale=2, min_width=480):
                gr.Markdown("## 2. Ask a question")
                gr.Markdown(
                    "Try: " + " · ".join(f"`{question}`" for question in SAMPLE_QUESTIONS[:2])
                )
                chatbot = gr.Chatbot(
                    label="Chat",
                    height=360,
                    placeholder="Ask a question to see a cited answer.",
                )
                question = gr.Textbox(
                    label="Your question",
                    placeholder="e.g. How much annual leave does an employee get?",
                    lines=2,
                )
                with gr.Row():
                    send_button = gr.Button("Send", variant="primary")
                    clear_button = gr.Button("Clear chat")
                chat_status = gr.Markdown(value="Waiting for a question.", show_label=False)

                with gr.Accordion("Retrieved chunks (top-k, similarity >= 0.30)", open=True):
                    retrieved_table = gr.Dataframe(
                        headers=RETRIEVED_COLUMNS,
                        interactive=False,
                        label="Retrieved context used for the answer",
                        wrap=True,
                        column_widths=[35, 150, 90, 70, 520],
                    )

        gr.Markdown(
            "---\n"
            "Security: questions and answers are screened against `banned_words.txt`. "
            "The LLM API key is stored as a Space Secret, never in the code."
        )

        demo.load(fn=pipeline.bootstrap_status, outputs=[kb_table, ingest_status])

        ingest_button.click(
            fn=pipeline.ingest_uploaded,
            inputs=[upload],
            outputs=[ingest_status, kb_table],
        )

        def respond(message: str, history: list[dict]):
            return pipeline.respond(message, history)

        for trigger in (question.submit, send_button.click):
            trigger(
                fn=respond,
                inputs=[question, chatbot],
                outputs=[chatbot, retrieved_table, chat_status],
            ).then(fn=lambda: "", outputs=[question])

        clear_button.click(
            fn=lambda: ([], [], "Chat cleared. Ask a new question."),
            outputs=[chatbot, retrieved_table, chat_status],
        )

    return demo


demo = build_demo()
