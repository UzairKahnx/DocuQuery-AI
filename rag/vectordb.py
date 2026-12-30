"""In-memory vector store with idempotent file ingestion.

Replaces ChromaDB with a lightweight numpy-based cosine-similarity store.
Works on any host - including read-only filesystems like Streamlit Cloud -
because nothing is persisted to disk between sessions.

The public surface (``get_collection``, ``total_chunks``, ``ingest_file``,
``knowledge_base_table``, ``clear_knowledge_base``) is unchanged so the rest
of the app keeps working without modification.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .chunking import chunk_records, file_fingerprint
from .config import COLLECTION_NAME
from .embeddings import embed_texts
from .loaders import load_file


class Collection:
    """In-memory collection with a Chroma-compatible ``query`` surface."""

    def __init__(self, name: str):
        self.name = name
        self._ids: list[str] = []
        self._documents: list[str] = []
        self._metadatas: list[dict] = []
        self._embeddings: list[np.ndarray] = []

    def count(self) -> int:
        return len(self._ids)

    def add(self, ids, documents, metadatas, embeddings) -> None:
        self._ids.extend(ids)
        self._documents.extend(documents)
        self._metadatas.extend(metadatas)
        self._embeddings.extend([np.asarray(e, dtype="float32") for e in embeddings])

    def query(self, query_embeddings, n_results: int, include: list[str]) -> dict:
        """Chroma-compatible query: returns ``documents``, ``metadatas``, ``distances``.

        Embeddings are L2-normalised by the encoder, so the dot product equals
        cosine similarity and ``distance = 1 - similarity``.
        """
        if not self._ids:
            return {"documents": [[]], "metadatas": [[]]}

        query_vec = np.asarray(query_embeddings[0], dtype="float32")
        matrix = np.stack(self._embeddings)
        sims = matrix @ query_vec  # cosine similarity
        order = np.argsort(-sims)[: min(n_results, len(self._ids))]

        documents = [[self._documents[i] for i in order]]
        metadatas = [[self._metadatas[i] for i in order]]
        distances = [[1.0 - float(sims[i]) for i in order]]
        return {"documents": documents, "metadatas": metadatas, "distances": distances}


# Collections are isolated per session so one user's uploaded documents never
# leak into another user's chat on a shared Streamlit server.
_collections: dict[str, Collection] = {}
_active_session: str = "default"


def set_session(session_id: str) -> None:
    """Bind the vector store to the current browser session."""
    global _active_session
    _active_session = str(session_id)


def get_collection() -> Collection:
    if _active_session not in _collections:
        _collections[_active_session] = Collection(COLLECTION_NAME)
    return _collections[_active_session]


def total_chunks() -> int:
    return get_collection().count()


def knowledge_base_table() -> list[list[str]]:
    """One row per ingested file, suitable for a Streamlit dataframe."""
    groups: dict[str, dict] = {}
    for meta in get_collection()._metadatas:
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


def ingested_hashes() -> set[str]:
    return {m.get("file_hash", "") for m in get_collection()._metadatas}


def is_ingested(file_hash: str) -> bool:
    return file_hash in ingested_hashes()


def ingest_file(path: str | Path, force: bool = False) -> dict:
    """Load -> chunk -> embed -> store one file.

    The SHA-256 fingerprint is stored with every chunk. Re-uploading the same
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
    get_collection().add(
        ids=[chunk["id"] for chunk in chunks],
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
        embeddings=vectors,
    )
    return {
        "status": "ingested",
        "source": source,
        "chunks": len(chunks),
        "message": f"Ingested '{source}': {len(chunks)} chunks from {len(records)} "
        f"loaded sections.",
    }


def clear_knowledge_base() -> None:
    """Reset the current session's in-memory collection."""
    _collections.pop(_active_session, None)
