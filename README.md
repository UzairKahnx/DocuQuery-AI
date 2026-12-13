---
title: HR SME RAG Assistant
emoji: 📚
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 6.32.0
app_file: app.py
pinned: false
---

# RAG Document Assistant

A document Q&A assistant that answers questions strictly from your uploaded files, with source citations.

🔗 [Live demo](<https://hr-sme-rag-assistant-bzajyiblyxrga5fmutkdn3.streamlit.app>)

## Features
- Upload PDF, DOCX, TXT, and CSV files
- Answers come only from your documents, with guardrails against made-up answers
- Source citations for every answer
- Gradio web interface, deployed on Hugging Face Spaces

## How It Works

```mermaid
flowchart LR
    A[Upload docs] --> B[Chunk + embed] --> C[(ChromaDB)] --> D[Retrieve] --> E[LLM answer + citations]
```

## Tech Stack
Python · Sentence-Transformers · ChromaDB · Gradio · <LLM you used>

## Installation
```bash
git clone https://github.com/<uzairkahnx>/<https://github.com/UzairKahnx/hr-sme-rag-assistant>.git
cd <https://github.com/UzairKahnx/hr-sme-rag-assistant>
pip install -r requirements.txt
python app.py
```

## Usage
1. Upload one or more documents.
2. Ask a question in the chat box.
3. Read the answer and the source it came from.


## Author
Uzair Khan · [LinkedIn](<https://www.linkedin.com/in/uzair-khan-bb7622351/>)





# HR Policy RAG Assistant

A Retrieval-Augmented Generation assistant that answers questions about HR
policies for small and medium-sized enterprises using **only** the documents
in its own knowledge base. The main source is the public
[GIZ / Jordan Ministry of Labour HR Manual for SMEs (2019)](https://www.giz.de/)
provided in `Book/`; small companion documents demonstrate the other file
formats. No private or confidential data is used.

## Live demo

**Streamlit Cloud:** https://hr-sme-rag-assistant-bzajyiblyxrga5fmutkdn3.streamlit.app/

(On first use, press **Load sample documents** or ask a question to index the
bundled files; the first run downloads the embedding model.)

## The pipeline

| Requirement | Implementation |
| --- | --- |
| **4 file types** | `rag/loaders.py` has one loader each for PDF (`.pdf`), Word (`.docx`), text (`.txt` / `.md`) and CSV (`.csv`). Samples for all four are in `sample_documents/`. |
| **Load with provenance** | Every loaded record keeps `source` (original file name) and `location` (page, row, line or paragraph number). |
| **Chunk + Embed** | `rag/chunking.py` makes ~900-character chunks (minimum ~540) with a 120-character overlap, preferring sentence boundaries. `rag/embeddings.py` embeds with `sentence-transformers/all-MiniLM-L6-v2`. |
| **ChromaDB** | `rag/vectordb.py` writes to a persistent collection (`data/chroma`, overridable with `CHROMA_PERSIST_DIR`). Each chunk carries text, vector and metadata. A SHA-256 fingerprint of the raw file is stored with every chunk, so re-uploading the same file is skipped; deterministic chunk IDs make duplicates impossible. |
| **Retrieval** | `rag/retrieval.py` takes the top 4 chunks by cosine similarity. If no chunk reaches the `MIN_SIMILARITY` threshold (0.30), the assistant says it couldn't find the answer in the documents. |
| **System prompt** | `rag/llm.py` instructs the LLM to use only the retrieved context, cite `file + page/row`, stay short (1-4 sentences), and say "I don't know" if the answer is absent. |
| **Banned words** | `rag/safety.py` checks both the question and the generated answer against `banned_words.txt`; a match replaces the output with a polite refusal. The question is screened *before* any retrieval or LLM call. |
| **Gradio app** | `gradio_app.py` provides upload, **Ingest** button, knowledge-base table, chat box and a retrieved-chunks panel. Launched by `app.py` on Hugging Face Spaces. |
| **Streamlit app** | `streamlit_app.py` offers the same controls for Streamlit Cloud. |

## Run locally

```bash
python -m pip install -r requirements.txt
python scripts/create_samples.py         # regenerate the sample files (optional)
python -m streamlit run streamlit_app.py  # http://localhost:8501
python -m streamlit run app.py            # same UI (compatibility entry point)
python app.py                            # Gradio UI at http://localhost:7860
```

The Streamlit UI renders immediately and indexes the bundled samples when you
press **Load sample documents** or ask your first question - this avoids a blank
page while the embedding model downloads on a cold start. Upload your own files
and press **Ingest** to add them.

### LLM API key (not stored in the repo)

The LLM call uses Groq by default; Gemini is also supported. Set one of these
environment variables locally, and the matching **Secret** in Streamlit Cloud
or in a Hugging Face Space:

| Variable | Streamlit Secret | Example model |
| --- | --- | --- |
| `GROQ_API_KEY` | `GROQ_API_KEY` | `llama-3.1-8b-instant` |
| `GEMINI_API_KEY` | `GEMINI_API_KEY` | `gemini-2.0-flash` |

`LLM_PROVIDER=gemini` switches the preferred provider. Without a key the app
runs in a clearly labelled offline extractive mode so the UI can still be
tested; deploying with a Secret gives fully generated, cited answers.

Example questions:

- How many days of annual leave does an employee get?
- What is the maximum length of the probationary period?
- How is overtime on a public holiday paid?
- Where are the fire extinguishers and first-aid kits?
- What is the penalty for paying below the minimum wage?
- What is the password for the HR portal?  *(blocked by the banned-word check)*

## Deploy to Hugging Face Spaces (Gradio)

1. Create a free Space with the **Gradio** SDK.
2. Upload `app.py`, `gradio_app.py`, `rag/`, `sample_documents/`,
   `requirements.txt`, `banned_words.txt`, `screenshot.png` and this
   `README.md`. The YAML front matter above sets `sdk: gradio` and
   `app_file: app.py`.
3. In **Space settings → Repository secrets**, add `GROQ_API_KEY` (or
   `GEMINI_API_KEY`). Never paste a key into a file or the repository.
4. The Space installs `requirements.txt` and runs `python app.py` on port 7860.
   The bundled sample documents are indexed automatically on first visit.

With `HF_TOKEN` and `GROQ_API_KEY` in your environment, you can automate this:

```bash
python scripts/deploy_space.py
```

The script creates the Space, uploads the code and stores the key as a Secret.

## Deploy to Streamlit Community Cloud

`streamlit_app.py` is the Streamlit UI and uses the same `rag/` pipeline.

1. Push this repository to GitHub and create a Streamlit Cloud app from it.
2. In **App settings → Main file path**, set **`streamlit_app.py`**.
   `app.py` also works: it runs the same script for older deployments.
3. In **App secrets**, add `GROQ_API_KEY` (or `GEMINI_API_KEY`).
   `streamlit_app.py` copies Secrets into environment variables before the
   pipeline is imported, so no key is written into the code or repository.
4. Deploy. The page renders immediately; click **Load sample documents** (or
   ask a question) to index the bundled samples. The first indexing downloads
   the embedding model and may take a few minutes on the free tier.

For Gemini, set `GEMINI_API_KEY` as a Secret and add `LLM_PROVIDER = "gemini"`
as another Secret.

The live deployment URL is recorded in `link.txt`.

## Project structure

```
RagModel/
├── app.py                      # dual entry point (Gradio / Streamlit)
├── gradio_app.py               # Gradio UI for Hugging Face Spaces
├── streamlit_app.py            # Streamlit UI / cloud entry point
├── banned_words.txt            # screened against question and answer
├── requirements.txt
├── README.md                   # this file
├── README.nd                   # copy for the assignment submission
├── link.txt                    # live deployment URL
├── screenshot.png              # UI screenshot
├── rag/
│   ├── config.py               # paths, model, thresholds (no secrets)
│   ├── loaders.py              # 4 loaders with source + page/row metadata
│   ├── chunking.py             # 900-char chunks, 120-char overlap, file hash
│   ├── embeddings.py           # all-MiniLM-L6-v2
│   ├── vectordb.py             # persistent ChromaDB + deduplication
│   ├── retrieval.py            # top-k + similarity gate
│   ├── llm.py                  # system prompt, Groq/Gemini, offline fallback
│   ├── safety.py               # banned-word screening
│   └── pipeline.py             # orchestration for the UI
├── scripts/
│   ├── create_samples.py       # regenerate DOCX / MD / TXT / CSV samples
│   ├── smoke_test.py           # end-to-end local checks
│   ├── deploy_space.py         # optional HF Space deployment helper
│   ├── make_submission_zip.py  # build the LMS archive
│   └── prepare_submission.py   # build the LMS-ready submission/ folder
└── sample_documents/
    ├── giz2019_en_hr-manual-small-and-medium-sized-enterprises.pdf
    ├── hr_onboarding_guide.docx
    ├── hr_policies_faq.md
    ├── hr_helpdesk_notes.txt
    └── leave_entitlements.csv
```

## Notes

- The knowledge base is scoped to the uploaded documents: retrieved context is
  the only thing sent to the LLM as evidence.
- Embeddings and ChromaDB data are created under `data/` and are ignored by git.
- All sample content is either public (the GIZ manual) or fictional (the
  companion files). Do not upload private documents to a public deployment.
