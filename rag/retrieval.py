"""Top-k semantic retrieval across multiple documents.

Retrieves the most relevant chunks from ALL loaded documents. Results are
sorted by similarity so the most relevant passages come first, regardless of
which document they came from.
"""

from __future__ import annotations

from .config import MIN_SIMILARITY, TOP_K
from .embeddings import embed_texts
from .vectordb import get_collection, total_chunks


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Return the most similar chunks above the similarity threshold.

    Similarity is cosine-based. When nothing clears the gate we fall back to
    the top-3 closest chunks so the assistant can still attempt an answer.
    Chunks may come from multiple loaded documents.
    """
    if not query.strip() or total_chunks() == 0:
        return []

    query_vector = embed_texts([query])[0]
    collection = get_collection()
    count = min(top_k, collection.count())
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=count,
        include=["documents", "metadatas", "distances"],
    )

    raw_hits: list[dict] = []
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        similarity = 1.0 - float(distance)
        raw_hits.append(
            {
                "text": document,
                "source": metadata.get("source", "unknown"),
                "location": metadata.get("location", "unknown"),
                "similarity": similarity,
            }
        )

    # Gate by similarity threshold.
    hits = [h for h in raw_hits if h["similarity"] >= MIN_SIMILARITY]

    # Fallback: if nothing passed the gate, surface the closest chunks.
    if not hits and raw_hits:
        hits = raw_hits[:3]

    return hits
