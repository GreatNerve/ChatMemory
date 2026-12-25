"""Extra Chroma collections per workspace (chunks, facts, reply pairs) next to the message index."""

from __future__ import annotations

from app.services import vector_index
from app.services.chroma import get_collection
from typing import Any, Literal

IndexName = Literal["chunks", "facts", "pairs"]
_BATCH = 500


def replace(
    workspace_id: str,
    name: IndexName,
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict[str, Any]] | None = None,
) -> None:
    """Rewrite one collection from scratch."""
    if vector_index.using_file_store():
        return
    collection = get_collection(workspace_id, name, reset=True)
    for i in range(0, len(ids), _BATCH):
        collection.add(
            ids=ids[i : i + _BATCH],
            embeddings=embeddings[i : i + _BATCH],
            metadatas=metadatas[i : i + _BATCH] if metadatas else None,
        )


def search(
    workspace_id: str,
    name: IndexName,
    vector: list[float],
    top_k: int,
    where: dict[str, Any] | None = None,
) -> list[tuple[str, float]]:
    """(id, cosine similarity), best first. Empty when this index was never built."""
    if vector_index.using_file_store():
        return []
    collection = get_collection(workspace_id, name)
    if collection.count() == 0:
        return []
    result = collection.query(
        query_embeddings=[vector], n_results=top_k, where=where, include=["distances"]
    )
    return [
        (item_id, 1.0 - float(distance))
        for item_id, distance in zip(result["ids"][0], result["distances"][0], strict=True)
    ]
