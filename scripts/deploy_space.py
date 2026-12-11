"""Deploy the app to a free Hugging Face Gradio Space.

Credentials are read from environment variables only:
    HF_TOKEN       - Hugging Face write token
    GROQ_API_KEY   - (or GEMINI_API_KEY) stored as a Space Secret
    HF_REPO_ID     - optional, defaults to <username>/hr-sme-rag-assistant

Run: python scripts/deploy_space.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from huggingface_hub import HfApi  # noqa: E402


def main() -> None:
    token = os.getenv("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN in your environment before deploying.")

    api = HfApi(token=token)
    username = api.whoami()["name"]
    repo_id = os.getenv("HF_REPO_ID", f"{username}/hr-sme-rag-assistant")

    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="gradio",
        exist_ok=True,
    )
    print(f"Uploading project to https://huggingface.co/spaces/{repo_id} ...")
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=repo_id,
        repo_type="space",
        ignore_patterns=[
            "data/**",
            "__pycache__/**",
            "**/__pycache__/**",
            "*.pyc",
            "_pdf_text_preview.txt",
            "*.zip",
            "*.zop",
            ".git/**",
        ],
    )

    for secret_name in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        value = os.getenv(secret_name)
        if value:
            api.add_space_secret(repo_id, secret_name, value)
            print(f"Stored {secret_name} as a Space Secret (value never uploaded in code).")

    print(f"Live app: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
