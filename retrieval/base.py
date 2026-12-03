"""What every retriever returns, and the interface they share."""

from dataclasses import dataclass
from typing import Protocol

from ingest.chunking import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float


class Retriever(Protocol):
    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Best-first hits; at most k."""
        ...
