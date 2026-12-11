"""Build a clean `submission/` folder containing only LMS-required files.

The folder is intentionally ignored by git: GitHub keeps the project code,
while the LMS gets the ready-to-upload archive plus the same files loose for
quick checking.

Run: python scripts/prepare_submission.py
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "submission"
ARCHIVE = ROOT / "uzair_ragproject.zip"

CODE_FILES = [
    "app.py",
    "gradio_app.py",
    "streamlit_app.py",
    "requirements.txt",
    "banned_words.txt",
    "rag",
    "scripts",
    "sample_documents",
]


IGNORED = shutil.ignore_patterns(
    "__pycache__", "*.pyc", ".env", "*.zip", "*.zop", "data", ".git"
)


def copy_path(source: Path, target: Path) -> None:
    if source.is_dir():
        shutil.copytree(source, target, dirs_exist_ok=True, ignore=IGNORED)
    else:
        shutil.copyfile(source, target)


def main() -> None:
    if not ARCHIVE.exists():
        raise SystemExit("Run scripts/make_submission_zip.py first.")

    if DEST.exists():
        shutil.rmtree(DEST)
    (DEST / "Code").mkdir(parents=True)
    (DEST / "Screenshot").mkdir(parents=True)

    for name in CODE_FILES:
        copy_path(ROOT / name, DEST / "Code" / name)

    for name in ("README.md", "README.nd", "link.txt"):
        shutil.copyfile(ROOT / name, DEST / name)
    shutil.copyfile(ROOT / "screenshot.png", DEST / "Screenshot" / "screenshot.png")
    shutil.copyfile(ARCHIVE, DEST / ARCHIVE.name)
    shutil.copyfile(ROOT / "uzair_ragproject.zop", DEST / "uzair_ragproject.zop")

    with zipfile.ZipFile(ARCHIVE) as archive:
        bad = archive.testzip()
        if bad:
            raise SystemExit(f"Archive is corrupt: {bad}")
        count = len(archive.namelist())

    print(f"Prepared {DEST} with {count} archived files and loose copies for checking.")
    for path in sorted(DEST.rglob("*")):
        if path.is_file():
            print(" ", path.relative_to(DEST))


if __name__ == "__main__":
    main()
