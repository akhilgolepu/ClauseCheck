from pathlib import Path

import numpy as np
import pytest

from ingest.chunking import Chunk
from ingest.schema import Clause
from retrieval.base import Hit
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever, Embedder
from retrieval.expand import CrossRefExpander
from retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from retrieval.rerank import RerankedRetriever


def _chunk(cid: str, text: str, header: str = "") -> Chunk:
    return Chunk(chunk_id=cid, doc_id="D", text=text, start=0, end=len(text), header=header)


CHUNKS = [
    _chunk("a", "audit trails record operator entries"),
    _chunk("b", "electronic signatures are unique to one person"),
    _chunk("c", "risk review of outputs", header="Quality Risk Management"),
]


class KeywordEncoder:
    """Deterministic stand-in for a sentence-transformer: one axis per keyword."""

    VOCAB = ["audit", "signature", "risk"]

    def __init__(self) -> None:
        self.calls = 0

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls += 1
        rows = [[float(w in t.lower()) for w in self.VOCAB] for t in texts]
        m = np.array(rows, dtype=np.float32) + 1e-3
        return m / np.linalg.norm(m, axis=1, keepdims=True)


def test_bm25_indexes_headers() -> None:
    hits = BM25Retriever(CHUNKS).search("quality management", 3)
    assert [h.chunk.chunk_id for h in hits] == ["c"]


def test_dense_ranks_by_cosine_and_applies_prefixes(tmp_path: Path) -> None:
    encoder = KeywordEncoder()
    embedder = Embedder(encoder, "fake/model", query_prefix="q: ", cache_dir=tmp_path)
    hits = DenseRetriever(CHUNKS, embedder).search("who signs: signature rules", 2)
    assert hits[0].chunk.chunk_id == "b"
    assert hits[0].score > hits[1].score


def test_passage_embeddings_are_cached_on_disk(tmp_path: Path) -> None:
    first = KeywordEncoder()
    DenseRetriever(CHUNKS, Embedder(first, "fake/model", cache_dir=tmp_path))
    assert (tmp_path / "fake__model.npz").is_file()
    second = KeywordEncoder()
    DenseRetriever(CHUNKS, Embedder(second, "fake/model", cache_dir=tmp_path))
    assert second.calls == 0  # every passage came from the cache


def test_rrf_rewards_agreement_between_rankings() -> None:
    a, b, c = (_chunk(x, x) for x in "abc")
    fused = reciprocal_rank_fusion([[Hit(a, 9), Hit(b, 8)], [Hit(b, 0.9), Hit(c, 0.8)]], rrf_k=60)
    assert [h.chunk.chunk_id for h in fused] == ["b", "a", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)


def test_hybrid_fuses_bm25_and_dense(tmp_path: Path) -> None:
    dense = DenseRetriever(CHUNKS, Embedder(KeywordEncoder(), "fake/model", cache_dir=tmp_path))
    hits = HybridRetriever([BM25Retriever(CHUNKS), dense]).search("audit trails", 3)
    assert hits[0].chunk.chunk_id == "a"


def _clause(doc: str, cid: str, refs: list[str]) -> Clause:
    return Clause(
        doc_id=doc,
        version="v",
        effective_date=None,
        section_path=[],
        clause_id=cid,
        title=None,
        text=cid,
        cross_refs=refs,
    )


class FixedRetriever:
    def __init__(self, hits: list[Hit]) -> None:
        self.hits = hits

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return self.hits[:k]


def test_expansion_inserts_referenced_clauses_after_the_citing_hit() -> None:
    clauses = [
        _clause("P11", "11.30", ["11.10", "Q-DOC"]),  # same-doc section ref, doc-level ref
        _clause("P11", "11.10", []),
        _clause("P11", "11.10(a)", []),
        _clause("P11", "11.70", []),
        _clause("Q-DOC", "5.3", ["OTHER:1.6.1"]),  # cross-document clause ref
        _clause("OTHER", "1.6.1", []),
    ]
    chunks = {c.key: _chunk(c.key, c.text) for c in clauses}
    first = FixedRetriever(
        [
            Hit(chunks["P11:11.30"], 0.9),
            Hit(chunks["P11:11.70"], 0.8),
            Hit(chunks["Q-DOC:5.3"], 0.7),
        ]
    )
    expander = CrossRefExpander(first, list(chunks.values()), clauses, top_n=3)
    ids = [h.chunk.chunk_id for h in expander.search("q", 10)]
    assert ids == ["P11:11.30", "P11:11.10", "P11:11.70", "Q-DOC:5.3", "OTHER:1.6.1"]


def test_expansion_only_follows_the_top_n_hits() -> None:
    clauses = [_clause("D", "1", []), _clause("D", "2", ["3"]), _clause("D", "3", [])]
    chunks = {c.key: _chunk(c.key, c.text) for c in clauses}
    first = FixedRetriever([Hit(chunks["D:1"], 0.9), Hit(chunks["D:2"], 0.8)])
    ids = [
        h.chunk.chunk_id
        for h in CrossRefExpander(first, list(chunks.values()), clauses, top_n=1).search("q")
    ]
    assert ids == ["D:1", "D:2"]


class LengthScorer:
    """Stand-in cross-encoder: prefers longer passages."""

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [len(p) / 10 - 3 for _, p in pairs]


def test_reranker_reorders_candidates_and_returns_probabilities() -> None:
    hits = RerankedRetriever(BM25Retriever(CHUNKS), LengthScorer(), depth=10).search(
        "audit trails electronic signatures risk", 3
    )
    assert [h.chunk.chunk_id for h in hits] == ["b", "c", "a"]
    assert all(0 < h.score < 1 for h in hits)


def test_postgres_backends_require_a_store() -> None:
    from retrieval.pipeline import build_retriever, needs_postgres

    cfg = {"method": "bm25", "lexical": "pg_fts"}
    assert needs_postgres(cfg)
    assert not needs_postgres({"method": "hybrid"})
    with pytest.raises(ValueError, match="reads Postgres"):
        build_retriever(CHUNKS, cfg)
