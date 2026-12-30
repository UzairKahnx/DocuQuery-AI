# DocuQuery AI

**Ask questions. Get answers grounded in your documents.**

DocuQuery AI is a general-purpose Retrieval-Augmented Generation (RAG)
assistant built with **Streamlit**. Upload any document — PDF, Word, text,
Markdown or CSV — and ask questions about it in natural language. Every answer
is generated **only** from the uploaded document and cites the exact source
location, so you always know where a claim came from.

**Live demo:** https://docuquery-ai-m8vngrqq4n8czbtk4ixzjf.streamlit.app/

**Source code:** https://github.com/UzairKahnx/DocuQuery-AI

---

## How it works

1. **Upload a document** using the sidebar. Supported formats: `.pdf`, `.docx`,
   `.txt`, `.md`, `.csv`.
2. The file is parsed, split into overlapping chunks, embedded, and stored in a
   persistent vector database (ChromaDB).
3. **Ask a question** in the chat. The most relevant chunks are retrieved by
   cosine similarity, and an LLM answers using only that evidence.
4. Every answer includes **source citations** (file name + page / row / line /
   paragraph), following a strict "no outside knowledge" system prompt.

Uploading a new document **replaces** the current one — the assistant knows only
about the file you just loaded. A **Load demo documents** button restores the
bundled samples whenever you want to try the app again.

---

## Features

- **Any document, any topic** — PDF, Word, TXT, MD and CSV are all supported.
- **Single-document focus** — each upload replaces the previous knowledge base,
  keeping answers precise and scoped to one file.
- **Grounded, cited answers** — responses reference the exact page / row / line
  the evidence came from and never invent information.
- **Pluggable LLM** — Groq by default, Gemini supported, with a clearly labelled
  offline extractive fallback when no API key is configured.
- **Safety screening** — questions and answers are checked against a
  configurable banned-word list.
- **Clean chat UI** — a professional, theme-aware interface (light and dark
  mode) with a natural conversation flow.
- **Demo ready** — bundled sample documents let new users try the platform
  immediately, no setup required.

---

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py       # http://localhost:8501
```

Optional helpers:

```bash
python scripts/create_samples.py   # regenerate the bundled sample files
python scripts/smoke_test.py       # end-to-end pipeline checks
```

---

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub and create a Streamlit Cloud app from it.
2. In **App settings → Main file path**, set **`streamlit_app.py`**.
   (`app.py` is a compatibility shim that runs the same UI.)
3. In **App secrets**, add `GROQ_API_KEY` (or `GEMINI_API_KEY`). Secrets are
   copied into environment variables before the pipeline is imported, so no key
   is ever written into the code or repository.
4. Deploy. On first load the app indexes the bundled demo documents; this
   downloads the embedding model and may take a few minutes on the free tier.

### LLM API keys (never stored in the repo)

The LLM call supports **OpenAI, Groq, and Gemini**. Users can paste their own
key directly in the sidebar (session-only), or configure a Secret for deployment.

| Variable | Streamlit Secret | Example model |
| --- | --- | --- |
| `OPENAI_API_KEY` | `OPENAI_API_KEY` | `gpt-4.1-mini` |
| `GROQ_API_KEY` | `GROQ_API_KEY` | `openai/gpt-oss-20b` |
| `GEMINI_API_KEY` | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` |

Set `LLM_PROVIDER` (`openai`, `groq`, or `gemini`) as an additional Secret to
prefer a provider. Without a key, the app runs in a labelled offline extractive
mode so the interface can still be tested.

---

## Example questions

With the bundled demo documents loaded, try:

- Summarise the key points of the document.
- What are the main policies described in this file?
- What benefits are mentioned in the document?
- List the important rules and who they apply to.

After uploading your own file, ask anything about its contents — for example,
*"What are the key terms of this contract?"* or
*"Summarise the findings of this report."*

---

## Project structure

```
docuquery-ai/
├── streamlit_app.py            # Streamlit UI / cloud entry point
├── app.py                      # compatibility shim -> streamlit_app.py
├── banned_words.txt            # screened against question and answer
├── requirements.txt
├── README.md                   # this file
├── rag/
│   ├── config.py               # paths, model, thresholds (no secrets)
│   ├── loaders.py              # loaders with source + page/row metadata
│   ├── chunking.py             # 900-char chunks, 120-char overlap, file hash
│   ├── embeddings.py           # all-MiniLM-L6-v2
│   ├── vectordb.py             # persistent ChromaDB + deduplication
│   ├── retrieval.py            # top-k + similarity gate
│   ├── llm.py                  # system prompt, Groq/Gemini, offline fallback
│   ├── safety.py               # banned-word screening
│   └── pipeline.py             # orchestration for the UI
├── scripts/
│   ├── create_samples.py       # regenerate the bundled sample files
│   └── smoke_test.py           # end-to-end local checks
└── sample_documents/
    ├── company_handbook.pdf
    ├── employee_guide.docx
    ├── company_handbook.md
    ├── company_faq.md
    ├── helpdesk_notes.txt
    └── benefits.csv
```

> The sample files are bundled demo content only. They demonstrate the four
> supported formats with a neutral company-handbook theme — upload your own
> document to use DocuQuery AI for any topic.

---

## Notes

- The knowledge base is scoped to the current document: retrieved context is
  the only thing sent to the LLM as evidence. Uploading replaces it entirely.
- Embeddings and ChromaDB data are created under `data/` and are ignored by git.
- All bundled sample content is either public or fictional. Do not upload
  private or confidential documents to a public deployment.
