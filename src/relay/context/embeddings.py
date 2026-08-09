"""Vector store for semantic search over code chunks (LanceDB)."""

from __future__ import annotations

from pathlib import Path

from relay.context.indexer import CodeChunk


class EmbeddingIndex:
    """Thin wrapper around LanceDB for storing and querying code embeddings."""

    def __init__(self, db_path: Path = Path(".relay/index")) -> None:
        self.db_path = db_path
        # TODO: open/create LanceDB table

    def upsert(self, chunks: list[CodeChunk]) -> None:
        """Embed *chunks* and upsert into the vector store."""
        # TODO: batch embed via litellm.embedding(), write to LanceDB

    def search(self, query: str, top_k: int = 10) -> list[CodeChunk]:
        """Return the *top_k* most semantically similar chunks."""
        # TODO: embed query, vector search in LanceDB
        return []
