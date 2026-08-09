"""Hybrid retrieval: semantic search + ripgrep exact-match fusion."""

from __future__ import annotations

import subprocess
from pathlib import Path

from relay.context.embeddings import EmbeddingIndex
from relay.context.indexer import CodeChunk


class HybridRetriever:
    def __init__(self, repo: Path, index: EmbeddingIndex) -> None:
        self.repo = repo
        self.index = index

    def retrieve(self, query: str, top_k: int = 15) -> list[CodeChunk]:
        semantic = self.index.search(query, top_k=top_k)
        exact = self._ripgrep(query)
        # Deduplicate and merge; exact matches float to the top
        seen: set[tuple[Path, int]] = set()
        merged: list[CodeChunk] = []
        for chunk in exact + semantic:
            key = (chunk.file, chunk.start_line)
            if key not in seen:
                seen.add(key)
                merged.append(chunk)
        return merged[:top_k]

    def _ripgrep(self, pattern: str) -> list[CodeChunk]:
        """Run ripgrep for exact symbol references."""
        result = subprocess.run(
            ["rg", "--json", pattern, str(self.repo)],
            capture_output=True,
            text=True,
        )
        # TODO: parse ripgrep JSON output into CodeChunk list
        return []
