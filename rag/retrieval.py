"""Top-k semantic retrieval across multiple documents.

Handles two query types:
- Specific questions: cosine similarity retrieval with a relevance gate.
- Broad / document-level questions (e.g. "summarise the document", "what are
  the main policies"): gathers a diverse sample of chunks across all loaded
  documents so the LLM has enough material to synthesize an overview.
"""

from __future__ import annotations

import random

from .config import MIN_SIMILARITY, TOP_K
from .embeddings import embed_texts
from .vectordb import get_collection, total_chunks

_BROAD_PHRASES = (
    "summar", "key point", "main point", "main polic", "overview",
    "what is this", "what's this", "about this document", "about this file",
    "what does this", "describe", "outline", "highlights", "main idea",
    "key term", "give me a summary", "brief", "contents of",
)


def _is_broad_query(query: str) -> bool:
    lowered = query.lower()
    return any(phrase in lowered for phrase in _BROAD_PHRASES)


def retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    """Return the most relevant chunks above the similarity threshold.

    Similarity is cosine-based. When the query is broad (summary/overview)
    or nothing clears the gate, we fall back to a diverse sample of chunks
    from the loaded documents so the assistant can still give a useful answer.
    Chunks may come from multiple loaded documents.
    """
    if not query.strip() or total_chunks() == 0:
        return []

    collection = get_collection()
    count = min(top_k, collection.count())

    query_vector = embed_texts([query])[0]
    result = collection.query(
        query_embeddings=[query_vector],
        n_results=count,
        include=["documents", "metadatas", "distances"],
    )

    raw_hits: list[dict] = []
    for document, metadata, distance in zip(
        result["documents"][0], result["metadatas"][0], result["distances"][0]
    ):
        raw_hits.append(
            {
                "text": document,
                "source": metadata.get("source", "unknown"),
                "location": metadata.get("location", "unknown"),
                "similarity": 1.0 - float(distance),
            }
        )

    # Broad queries need diverse coverage rather than a tight semantic match.
    if _is_broad_query(query):
        return _diverse_sample(max(6, min(10, collection.count())))

    # Gate by similarity threshold.
    hits = [h for h in raw_hits if h["similarity"] >= MIN_SIMILARITY]

    # Fallback: if nothing passed the gate, return the closest chunks.
    if not hits and raw_hits:
        hits = raw_hits[:4]

    return hits


def _diverse_sample(limit: int) -> list[dict]:
    """Sample chunks across all loaded documents for overview questions."""
    collection = get_collection()
    metadatas = collection._metadatas
    documents = collection._documents
    if not documents:
        return []

    # Group indices by source document so every file contributes.
    by_source: dict[str, list[int]] = {}
    for idx, meta in enumerate(metadatas):
        by_source.setdefault(meta.get("source", "unknown"), []).append(idx)

    picked: list[int] = []
    sources = list(by_source)
    # Round-robin across sources, taking spread-out chunks from each file.
    round_no = 0
    while len(picked) < limit and any(
        round_no < len(by_source[s]) for s in sources
    ):
        for source in sources:
            indices = by_source[source]
            # Take evenly spaced positions to cover the document.
            pos = int((round_no + 0.5) / max(1, min(limit, len(indices))) * len(indices))
            pos = min(pos, len(indices) - 1)
            candidate = indices[pos]
            if candidate not in picked:
                picked.append(candidate)
            if len(picked) >= limit:
                break
        round_no += 1

    return [
        {
            "text": documents[i],
            "source": metadatas[i].get("source", "unknown"),
            "location": metadatas[i].get("location", "unknown"),
            "similarity": 1.0,
        }
        for i in picked
    ]
