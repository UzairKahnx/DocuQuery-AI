# HR Policy RAG Assistant

A Retrieval-Augmented Generation assistant, built with **Streamlit**, that
answers questions about HR policies for small and medium-sized enterprises using
**only** the documents in its own knowledge base. The bundled
[GIZ / Jordan Ministry of Labour HR Manual for SMEs (2019)](https://www.giz.de/)
is loaded automatically on first visit so new users can experience the platform
immediately. No private or confidential data is included.

## Features

- **Ready to try:** the HR Manual (plus small companion files) is indexed on the
  first visit - just open the app and start asking.
- **Add your own documents:** upload a PDF or Word (`.docx`) file - also TXT/MD
  and CSV - and press **Add to knowledge base** to ask questions about that
  file. Re-uploading the same file adds no duplicates.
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
3. In **App secrets**, add `GROQ_API_KEY` (or `GEMINI_API_KEY`).
   `streamlit_app.py` copies secrets into environment variables before the
   pipeline is imported, so no key is written into the code or repository.
4. Deploy. On first load the app indexes the bundled HR Manual; this downloads
   the embedding model and can take a few minutes on the free tier.

### LLM API key (not stored in the repo)

The LLM call uses Groq by default; Gemini is also supported.

| Variable | Streamlit Secret | Example model |
| --- | --- | --- |
| `GROQ_API_KEY` | `GROQ_API_KEY` | `llama-3.1-8b-instant` |
| `GEMINI_API_KEY` | `GEMINI_API_KEY` | `gemini-2.0-flash` |

Set `LLM_PROVIDER = "gemini"` as an additional Secret to prefer Gemini. Without
a key the app runs in a clearly labelled offline extractive mode so the UI can
still be tested.

Example questions:

- How many days of annual leave does an employee get?
- What is the maximum length of the probationary period?
- How is overtime on a public holiday paid?
- Where are the fire extinguishers and first-aid kits?
- What is the password for the HR portal? *(blocked by the banned-word check)*

## Project structure

```
RagModel/
├── streamlit_app.py            # Streamlit UI / cloud entry point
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
    └── leave_entitlements.csv
```

## Notes

- The knowledge base is scoped to the uploaded documents: retrieved context is
  the only thing sent to the LLM as evidence.
- Embeddings and ChromaDB data are created under `data/` and are ignored by git.
- All sample content is either public (the GIZ manual) or fictional (the
  companion files). Do not upload private documents to a public deployment.
