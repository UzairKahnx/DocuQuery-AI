"""Build the submission archive for the assignment.

Creates `uzair_ragproject.zip` (and an identically named `.zop` copy for the
spelling used in the brief) containing only code, docs, samples and the
screenshot. No API keys, local databases or temporary files are included.

Run: python scripts/make_submission_zip.py
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "uzair_ragproject"
ZIP_PATH = ROOT / f"{NAME}.zip"
ZOP_PATH = ROOT / f"{NAME}.zop"

FILES = [
    "app.py",
    "gradio_app.py",
    "streamlit_app.py",
    "banned_words.txt",
    "requirements.txt",
    "README.md",
    "README.nd",
    "link.txt",
    "screenshot.png",
    ".gitignore",
    "rag/__init__.py",
    "rag/config.py",
    "rag/loaders.py",
    "rag/chunking.py",
    "rag/embeddings.py",
    "rag/vectordb.py",
    "rag/retrieval.py",
    "rag/llm.py",
    "rag/safety.py",
    "rag/pipeline.py",
    "scripts/create_samples.py",
    "scripts/smoke_test.py",
    "scripts/make_submission_zip.py",
    "scripts/prepare_submission.py",
    "scripts/deploy_space.py",
    "sample_documents/giz2019_en_hr-manual-small-and-medium-sized-enterprises.pdf",
    "sample_documents/hr_onboarding_guide.docx",
    "sample_documents/hr_policies_faq.md",
    "sample_documents/hr_helpdesk_notes.txt",
    "sample_documents/leave_entitlements.csv",
]


def main() -> None:
    missing = [name for name in FILES if not (ROOT / name).exists()]
    if missing:
        raise SystemExit(f"Missing submission files: {missing}")

    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in FILES:
            archive.write(ROOT / name, arcname=f"{NAME}/{name}")

    shutil.copyfile(ZIP_PATH, ZOP_PATH)
    print(f"Created {ZIP_PATH.name} ({ZIP_PATH.stat().st_size / 1024 / 1024:.1f} MB)")
    print(f"Created {ZOP_PATH.name} (same archive, brief's spelling)")


if __name__ == "__main__":
    main()
