"""End-to-end checks for the RAG pipeline (run from the project root).

    python scripts/smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag import pipeline, retrieval, vectordb  # noqa: E402
from rag.chunking import split_text  # noqa: E402
from rag.config import SAMPLE_DIR  # noqa: E402


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"{'PASS' if condition else 'FAIL'}  {label}" + (f"  ({detail})" if detail else ""))
    if not condition:
        raise AssertionError(label)


def main() -> None:
    print("Resetting the knowledge base for a clean test...")
    vectordb.clear_knowledge_base()

    samples = sorted(SAMPLE_DIR.glob("*"))
    check("four file types present", len({p.suffix for p in samples}) >= 4)
    check(
        "both UI entry points exist",
        (ROOT / "streamlit_app.py").exists()
        and (ROOT / "gradio_app.py").exists()
        and (ROOT / "app.py").exists(),
    )

    stats = []
    for path in samples:
        result = vectordb.ingest_file(path)
        print(" ", result["message"])
        stats.append(result)
    check("all sample files ingested", all(s["status"] == "ingested" for s in stats))

    count_after_first_pass = vectordb.total_chunks()
    check("chunks stored", count_after_first_pass > 20, str(count_after_first_pass))

    again = vectordb.ingest_file(SAMPLE_DIR / "hr_policies_faq.md")
    check("re-upload is skipped", again["status"] == "skipped")
    check("no duplicates created", vectordb.total_chunks() == count_after_first_pass)

    chunks = split_text((SAMPLE_DIR / "hr_policies_faq.md").read_text(encoding="utf-8"))
    sizes = [len(chunk) for chunk in chunks]
    check("chunk sizes in 500-1000 band", all(500 <= size <= 1100 for size in sizes), str(sizes[:8]))

    table = vectordb.knowledge_base_table()
    check("knowledge base table has all files", len(table) == len(samples))
    check(
        "table keeps source file names",
        any(row[0] == "hr_onboarding_guide.docx" for row in table),
    )

    hits = retrieval.retrieve("How many days of annual leave are employees entitled to?")
    check("retrieval returns hits", bool(hits))
    check(
        "hits keep source and location",
        all(hit["source"] and hit["location"] for hit in hits),
        f"{hits[0]['source']}, {hits[0]['location']}" if hits else "",
    )

    history, shown, status = pipeline.respond(
        "How is overtime paid on a public holiday?", []
    )
    check("answer added to chat", len(history) == 2)
    check("retrieved chunks shown", bool(shown))
    check("answer cites a source", "[" in history[-1]["content"])
    print("  answer:", history[-1]["content"][:220].replace("\n", " "))

    no_hits = retrieval.retrieve("quantum chromodynamics and alpine gardening")
    check("unrelated query has no hits", not no_hits)
    history, shown, status = pipeline.respond("quantum chromodynamics and alpine gardening", [])
    check("no-match response says I don't know", "don't know" in history[-1]["content"].lower())

    history, shown, status = pipeline.respond("What is the password for the HR portal?", [])
    check("banned question blocked", "can't help" in history[-1]["content"].lower())
    check("blocked question returns no chunks", not shown)

    original_answer = pipeline.llm.answer
    pipeline.llm.answer = lambda question, chunks: ("The password is 1234", "llm:test")
    try:
        history, shown, status = pipeline.respond("What is the annual leave policy?", [])
        check("banned answer withheld", "can't help" in history[-1]["content"].lower())
        check("answer screening keeps retrieved context", bool(shown))
    finally:
        pipeline.llm.answer = original_answer

    print("\nAll smoke tests passed.")


if __name__ == "__main__":
    main()
