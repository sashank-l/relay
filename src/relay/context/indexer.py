"""AST-aware repo indexer using tree-sitter.

Chunks code at function/class boundaries — not arbitrary line splits.
Only re-indexes files whose mtime/hash has changed since the last run.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class CodeChunk:
    file: Path
    symbol: str          # fully-qualified function/class name
    start_line: int
    end_line: int
    text: str
    language: str


class RepoIndexer:
    def __init__(self, repo: Path) -> None:
        self.repo = repo
        self._cache: dict[Path, float] = {}  # path → mtime

    def index(self) -> list[CodeChunk]:
        """Return chunks for all changed files since the last call."""
        chunks: list[CodeChunk] = []
        for path in self.repo.rglob("*.py"):  # extend to other languages
            mtime = path.stat().st_mtime
            if self._cache.get(path) == mtime:
                continue
            self._cache[path] = mtime
            chunks.extend(self._parse(path))
        return chunks

    def _parse(self, path: Path) -> list[CodeChunk]:
        # TODO: use tree-sitter to extract function/class nodes
        return []
