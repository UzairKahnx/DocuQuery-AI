"""ChromaDB collection with idempotent file ingestion.

On a normal machine the collection is persisted under ``data/chroma``. On
read-only hosts such as Streamlit Cloud the app falls back to an in-memory
(Ephemeral) client, which keeps the app fully functional for the session.
"""

from __future__ import annotations

from pathlib import Path

import chromadb

from .chunking import chunk_records, file_fingerprint
from .config import COLLECTION_NAME
from .embeddings import embed_texts
from .loaders import load_file

_client = None
_collection = None


def get_client():
    """Return a singleton ChromaDB client.

    Tries ``chromadb.Client()`` (pure in-memory, no filesystem) first - this
    is the most compatible option on hosts like Streamlit Cloud where SQLite
    persistence can be restricted. Falls back to ``PersistentClient`` when a
    writable directory is available.
    """
    global _client
    if _client is None:
        try:
            _client = chromadb.Client()
        except Exception:
            _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    return _client


def get_collection():
    """Open (or create) the cosine-similarity collection."""
    global _collection
    if _collection is not None:
        return _collection

    client = get_client()

    # Prefer an existing collection - its configuration is already correct.
    try:
        _collection = client.get_collection(name=COLLECTION_NAME)
        return _collection
    except Exception:
        pass

    # Embeddings are L2-normalised, so the default distance metric gives the
    # same ranking as cosine similarity. Try creating with no config first
    # (most compatible), then progressively more specific options.
    for options in (
        {},
        {"configuration": {"hnsw": {"space": "cosine"}}},
        {"metadata": {"hnsw:space": "cosine"}},
    ):
        try:
            _collection = client.create_collection(name=COLLECTION_NAME, **options)
            return _collection
        except Exception:
            continue

    raise RuntimeError(f"Could not create ChromaDB collection '{COLLECTION_NAME}'")


def _all_metadata() -> list[dict]:
    data = get_collection().get(include=["metadatas"])
    return list(data.get("metadatas") or [])


def ingested_hashes() -> set[str]:
    return {meta.get("file_hash", "") for meta in _all_metadata()}


def is_ingested(file_hash: str) -> bool:
    return file_hash in ingested_hashes()


def knowledge_base_table() -> list[list[str]]:
    """One row per ingested file, suitable for a Streamlit dataframe."""
    groups: dict[str, dict] = {}
    for meta in _all_metadata():
        key = meta.get("file_hash", "")
        if key not in groups:
            groups[key] = {
                "source": meta.get("source", ""),
                "file_type": meta.get("file_type", ""),
                "chunks": 0,
                "locations": set(),
            }
        groups[key]["chunks"] += 1
        groups[key]["locations"].add(meta.get("location", ""))

    rows = []
    for item in groups.values():
        rows.append(
            [
                item["source"],
                item["file_type"].upper().lstrip("."),
                str(len(item["locations"])),
                str(item["chunks"]),
            ]
        )
    return sorted(rows, key=lambda row: row[0].lower())


def total_chunks() -> int:
    return get_collection().count()


def ingest_file(path: str | Path, force: bool = False) -> dict:
    """Load -> chunk -> embed -> store one file.

    The SHA-256 fingerprint is stored with every chunk.  Re-uploading the same
    file is detected and skipped, so no duplicates are created.
    """
    path = Path(path)
    file_hash = file_fingerprint(path)
    source = path.name
    file_type = path.suffix.lower()

    if not force and is_ingested(file_hash):
        return {
            "status": "skipped",
            "source": source,
            "chunks": 0,
            "message": f"'{source}' is already in the knowledge base (no duplicates added).",
        }

    records = load_file(path)
    if not records:
        return {
            "status": "empty",
            "source": source,
            "chunks": 0,
            "message": f"No readable text found in '{source}'.",
        }

    chunks = chunk_records(records, file_hash, source, file_type)
    if not chunks:
        return {
            "status": "empty",
            "source": source,
            "chunks": 0,
            "message": f"No chunks could be created from '{source}'.",
        }

    vectors = embed_texts([chunk["text"] for chunk in chunks])
    collection = get_collection()
    # Deterministic ids make a second add harmless even without the hash check.
    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        embeddings=vectors,
        metadatas=[chunk["metadata"] for chunk in chunks],
    )
    return {
        "status": "ingested",
        "source": source,
        "chunks": len(chunks),
        "message": f"Ingested '{source}': {len(chunks)} chunks from {len(records)} "
        f"loaded sections.",
    }


def clear_knowledge_base() -> None:
    """Delete the collection so the app can be reset (used by tests / UI)."""
    global _client, _collection
    try:
        get_client().delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    _client = None  # force a fresh client next time
