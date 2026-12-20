"""Top-k semantic retrieval with single-document focus.

Retrieves the most relevant chunks, then enforces single-document focus so the
assistant never mixes information from two different uploaded files in one
answer.
"""

from __future__ import annotations

from collections import Counter

from .config import MIN_SIMILARITY, TOP_K
from .embeddings import embed_texts
from .vectordb import get_collection, total_chunks


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Return the most similar chunks above the similarity threshold.

    Similarity is cosine-based. When nothing clears the gate we fall back to
    the top-3 closest chunks so the assistant can still attempt an answer.
    All returned chunks come from a SINGLE source document to avoid mixing
    unrelated files in one answer.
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

    # Enforce single-document focus: keep only chunks from the most frequent
    # source document so the assistant never mixes two files in one answer.
    if hits:
        sources = Counter(h["source"] for h in hits)
        top_source = sources.most_common(1)[0][0]
        hits = [h for h in hits if h["source"] == top_source]

    return hits
