"""Postgres store tests. Skipped unless Postgres is reachable (`make up`).

Each test runs in its own schema, dropped afterwards, so it never touches the
real tables. Set TEST_DATABASE_URL to point somewhere other than DATABASE_URL.
"""

import os
import uuid
from collections.abc import Iterator

import numpy as np
import psycopg
import pytest

from core.settings import get_settings
from ingest.chunking import Chunk
from ingest.schema import Clause
from retrieval.store import PgStore, or_query

URL = os.environ.get("TEST_DATABASE_URL", get_settings().database_url)


def _reachable() -> bool:
    try:
        psycopg.connect(URL, connect_timeout=2).close()
    except psycopg.Error:
        return False
    return True


requires_pg = pytest.mark.skipif(not _reachable(), reason="Postgres not reachable (make up)")


@pytest.fixture
def store() -> Iterator[PgStore]:
    s = PgStore.connect(URL)
    schema = f"test_{uuid.uuid4().hex[:8]}"
    s.conn.execute(f"CREATE SCHEMA {schema}")
    s.conn.execute(f"SET search_path TO {schema}, public")
    s.init_schema()
    try:
        yield s
    finally:
        s.conn.execute(f"DROP SCHEMA {schema} CASCADE")
        s.conn.close()


def _clause(doc: str, cid: str, text: str) -> Clause:
    return Clause(doc, "v1", None, ["Top"], cid, "T", text, ["x"], 1)


CLAUSES = [
    _clause("D1", "1", "Audit trails record operator entries and must be reviewed."),
    _clause("D1", "2", "Electronic signatures are unique to one individual."),
    _clause("D2", "1", "Risk review should consider new knowledge."),
]
# Version and effective date live on the document row (as in the manifest);
# clauses read them back from there.
DOCS = [
    {"doc_id": "D1", "title": "Doc one", "version": "v1"},
    {"doc_id": "D2", "title": "Doc two", "version": "v1"},
]
CHUNKS = [
    Chunk(c.key, c.doc_id, c.text, 0, len(c.text), [c.key], 12, f"{c.doc_id} > Top")
    for c in CLAUSES
]
VECTORS = np.array([[1, 0, 0], [0, 1, 0], [0.6, 0, 0.8]], dtype=np.float32)


def test_or_query_keeps_terms_only() -> None:
    assert or_query("Who signs a batch?") == "Who or signs or a or batch"
    assert or_query("?!") == ""


@requires_pg
def test_schema_is_idempotent(store: PgStore) -> None:
    store.init_schema()


@requires_pg
def test_corpus_and_index_round_trip(store: PgStore) -> None:
    store.load_corpus(DOCS, CLAUSES)
    store.load_index("idx", {"a": 1}, CHUNKS, VECTORS, "fake", "cv1")
    assert store.chunks("idx") == CHUNKS
    assert store.index_config("idx") == {"a": 1}
    assert store.clause("D1", "2") == CLAUSES[1]
    assert store.clause("D1", "9") is None
    # reloading replaces, it doesn't append
    store.load_index("idx", {"a": 2}, CHUNKS[:1], VECTORS[:1], "fake", "cv1")
    assert [c.chunk_id for c in store.chunks("idx")] == ["D1:1"]


@requires_pg
def test_full_text_matches_any_term_and_filters_by_document(store: PgStore) -> None:
    store.load_corpus(DOCS, CLAUSES)
    store.load_index("idx", {}, CHUNKS, None, None, None)
    hits = store.fts("idx", "how should audit trails be reviewed?", 5)
    assert hits[0][0] == "D1:1"
    assert {cid for cid, _ in hits} >= {"D1:1", "D2:1"}  # "reviewed" ~ "review"
    assert [cid for cid, _ in store.fts("idx", "review", 5, doc_ids=["D2"])] == ["D2:1"]
    assert store.fts("idx", "blockchain", 5) == []


@requires_pg
def test_pgvector_ranking_matches_in_memory_cosine(store: PgStore) -> None:
    store.load_corpus(DOCS, CLAUSES)
    store.load_index("idx", {}, CHUNKS, VECTORS, "fake", None)
    query = np.array([0.8, 0.1, 0.59], dtype=np.float32)
    query /= np.linalg.norm(query)
    expected = [CHUNKS[i].chunk_id for i in np.argsort(-(VECTORS @ query))]
    got = store.dense("idx", query, 3)
    assert [cid for cid, _ in got] == expected
    assert got[0][1] == pytest.approx(float(np.max(VECTORS @ query)), abs=1e-5)
