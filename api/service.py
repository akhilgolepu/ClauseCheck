"""Search service behind the API: the evaluated retrieval pipeline over the loaded index.

The API never loads data itself: `make index` loads the index, and the service
refuses to serve one that is missing or was built from another config or
corpus version, so what is served is what was evaluated. Models load on the
first search, not at import, so /health stays fast.
"""

import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from core.settings import PROJECT_ROOT, get_settings
from ingest.fetch import load_manifest
from ingest.schema import Clause
from retrieval.base import Hit, Retriever
from retrieval.load import index_signature
from retrieval.pipeline import build_retriever
from retrieval.store import PgStore

CONFIG_PATH = PROJECT_ROOT / "configs" / "retrieval.yaml"
FILTER_DEPTH = 50  # candidates fetched before a document filter is applied


class ServiceUnavailable(RuntimeError):
    """The database or the index isn't ready; the message says what to run."""


class SearchService:
    def __init__(self, config: dict[str, Any], database_url: str) -> None:
        self.config = config
        self.database_url = database_url
        self.index_name: str = config["name"]
        self.corpus_version: str | None = load_manifest(get_settings().corpus_manifest_path).get(
            "corpus_version"
        )
        self._store: PgStore | None = None
        self._retriever: Retriever | None = None
        self._lock = threading.Lock()

    def _connect(self) -> PgStore:
        if self._store is None:
            try:
                self._store = PgStore.connect(self.database_url)
            except Exception as exc:  # psycopg.OperationalError and friends
                raise ServiceUnavailable(f"database unavailable: {exc}") from exc
        return self._store

    def _ready(self) -> Retriever:
        with self._lock:
            if self._retriever is not None:
                return self._retriever
            store = self._connect()
            stored = store.index_config(self.index_name)
            if stored is None:
                raise ServiceUnavailable(f"index {self.index_name!r} not loaded: run `make index`")
            if stored != index_signature(self.config, self.corpus_version):
                raise ServiceUnavailable(
                    f"index {self.index_name!r} is stale for this config or corpus: "
                    "run `make index`"
                )
            chunks = store.chunks(self.index_name)
            self._retriever = build_retriever(
                chunks, self.config["retrieval"], store.clauses(), store, self.index_name
            )
            return self._retriever

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        retriever = self._ready()
        if not doc_ids:
            return retriever.search(query, k)
        hits = retriever.search(query, max(k, FILTER_DEPTH))
        return [h for h in hits if h.chunk.doc_id in doc_ids][:k]

    def clause(self, doc_id: str, clause_id: str) -> Clause | None:
        return self._connect().clause(doc_id, clause_id)


@lru_cache
def get_service() -> SearchService:
    config = yaml.safe_load(Path(CONFIG_PATH).read_text())
    return SearchService(config, get_settings().database_url)
