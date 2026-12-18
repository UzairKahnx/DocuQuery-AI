# DocuQuery AI

A general-purpose Retrieval-Augmented Generation assistant, built with
**Streamlit**, that answers questions about **any document you upload** using
**only** that document's content. Answers cite the exact source file and
location, so you can trust where every claim comes from.

The app opens with a bundled demo document set (including the public
[GIZ / Jordan Ministry of Labour HR Manual for SMEs (2019)](https://www.giz.de/))
so new users can try it immediately. Uploading your own file **replaces** the
current knowledge base — the assistant then knows only about your file.

**Live demo:** https://hr-sme-rag-assistant-bzajyiblyxrga5fmutkdn3.streamlit.app/

## Features

- **Ready to try:** demo documents are indexed on first visit — just open the
  app and start asking.
- **Load any document:** upload a PDF, Word (`.docx`), TXT/MD or CSV file and
  press **Load document**. The previous document is cleared, so the assistant
  answers only from the new file.
- **Restore the demo:** press **Load demo documents** in the sidebar to bring
  back the bundled samples at any time.
- **Grounded, cited answers:** every answer refers to the source file and page /
  row / paragraph the evidence came from.
- **Safety:** questions and answers are screened against `banned_words.txt`.

## Run locally

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py       # http://localhost:8501
```

(Optional: `python scripts/create_samples.py` regenerates the companion sample
files; `python scripts/smoke_test.py` runs end-to-end checks.)

## Deploy to Streamlit Community Cloud

1. Push this repository to GitHub and create a Streamlit Cloud app from it.
2. In **App settings → Main file path**, set **`streamlit_app.py`**.
   (`app.py` is kept as a compatibility shim that runs the same UI.)
3. In **App secrets**, add `GROQ_API_KEY` (or `GEMINI_API_KEY`).
   `streamlit_app.py` copies secrets into environment variables before the
   pipeline is imported, so no key is written into the code or repository.
4. Deploy. On first load the app indexes the bundled demo documents; this
   downloads the embedding model and can take a few minutes on the free tier.

### LLM API key (not stored in the repo)

The LLM call uses Groq by default; Gemini is also supported.

| Variable | Streamlit Secret | Example model |
| --- | --- | --- |
| `GROQ_API_KEY` | `GROQ_API_KEY` | `llama-3.1-8b-instant` |
| `GEMINI_API_KEY` | `GEMINI_API_KEY` | `gemini-2.0-flash` |

Set `LLM_PROVIDER = "gemini"` as an additional Secret to prefer Gemini. Without
a key the app runs in a clearly labelled offline extractive mode so the UI can
still be tested.

Example questions for the bundled demo documents:

- How many days of annual leave does an employee get?
- What is the maximum length of the probationary period?
- How is overtime on a public holiday paid?
- Where are the fire extinguishers and first-aid kits?
- What is the password for the HR portal? *(blocked by the banned-word check)*

## Project structure

```
RagModel/
├── streamlit_app.py            # Streamlit UI / cloud entry point
├── app.py                      # compatibility shim -> streamlit_app.py
├── banned_words.txt            # screened against question and answer
├── requirements.txt
├── README.md                   # this file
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
│   └── smoke_test.py           # end-to-end local checks
└── sample_documents/
    ├── giz2019_en_hr-manual-small-and-medium-sized-enterprises.pdf
    ├── hr_onboarding_guide.docx
    ├── hr_policies_faq.md
    ├── hr_helpdesk_notes.txt
    ├── leave_entitlements.csv
    └── demo_employee_handbook.md
```

## Notes

- The knowledge base is scoped to the current document: retrieved context is
  the only thing sent to the LLM as evidence. Uploading replaces it entirely.
- Embeddings and ChromaDB data are created under `data/` and are ignored by git.
- All sample content is either public (the GIZ manual) or fictional (the
  companion files). Do not upload private documents to a public deployment.
