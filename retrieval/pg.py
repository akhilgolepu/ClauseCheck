"""Retrievers backed by the Postgres store, interchangeable with the in-memory ones."""

from ingest.chunking import Chunk
from retrieval.base import Hit
from retrieval.dense import Embedder
from retrieval.store import PgStore


class PgFullTextRetriever:
    """Postgres full-text search (ts_rank_cd); the FR-RET-1 alternative to BM25."""

    def __init__(self, store: PgStore, index_name: str, chunks: list[Chunk]) -> None:
        self.store = store
        self.index_name = index_name
        self.by_id = {c.chunk_id: c for c in chunks}

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rows = self.store.fts(self.index_name, query, k)
        return [Hit(self.by_id[cid], score) for cid, score in rows]


class PgVectorRetriever:
    """Exact cosine search over the index's stored embeddings."""

    def __init__(
        self, store: PgStore, index_name: str, chunks: list[Chunk], embedder: Embedder
    ) -> None:
        self.store = store
        self.index_name = index_name
        self.embedder = embedder
        self.by_id = {c.chunk_id: c for c in chunks}

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rows = self.store.dense(self.index_name, self.embedder.query(query), k)
        return [Hit(self.by_id[cid], score) for cid, score in rows]
