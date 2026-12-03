"""Build chunks and a retriever from a config dict.

The eval runner, the ablation grid and the API all build retrieval here, so
what is evaluated is what is served. Config shape (see configs/retrieval.yaml):

    chunking:  {strategy: fixed | clause, max_tokens, overlap_tokens, headers}
    retrieval: {method: bm25 | dense | hybrid, rrf_k, depth,
                lexical: bm25 | pg_fts, vectors: memory | pgvector,
                embedder: {model, query_prefix, passage_prefix},
                reranker: {enabled, model, depth},
                expand: {enabled, top_n}}
"""

from functools import lru_cache
from typing import Any

from ingest.chunking import Chunk, clause_chunks, fixed_size_chunks
from ingest.schema import Clause
from retrieval.base import Retriever
from retrieval.bm25 import BM25Retriever
from retrieval.dense import DenseRetriever, Embedder, SentenceTransformerEncoder
from retrieval.expand import CrossRefExpander
from retrieval.hybrid import HybridRetriever
from retrieval.pg import PgFullTextRetriever, PgVectorRetriever
from retrieval.rerank import CrossEncoderScorer, RerankedRetriever
from retrieval.store import PgStore


def build_chunks(
    clauses: list[Clause], cfg: dict[str, Any], doc_titles: dict[str, str] | None = None
) -> list[Chunk]:
    by_doc: dict[str, list[Clause]] = {}
    for clause in clauses:
        by_doc.setdefault(clause.doc_id, []).append(clause)
    strategy = cfg["strategy"]
    chunks: list[Chunk] = []
    for doc_id, doc_clauses in by_doc.items():
        if strategy == "fixed":
            chunks += fixed_size_chunks(
                doc_clauses, cfg.get("max_tokens", 500), cfg.get("overlap_tokens", 0)
            )
        elif strategy == "clause":
            chunks += clause_chunks(
                doc_clauses,
                cfg.get("max_tokens", 400),
                headers=cfg.get("headers", True),
                doc_title=(doc_titles or {}).get(doc_id),
            )
        else:
            raise ValueError(f"unknown chunking strategy {strategy!r}")
    return chunks


def _device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


@lru_cache
def _encoder(model: str) -> SentenceTransformerEncoder:
    return SentenceTransformerEncoder(model, device=_device())


@lru_cache
def _scorer(model: str) -> CrossEncoderScorer:
    return CrossEncoderScorer(model, device=_device())


def build_embedder(cfg: dict[str, Any]) -> Embedder:
    model = cfg["model"]
    return Embedder(
        _encoder(model),
        model,
        query_prefix=cfg.get("query_prefix", ""),
        passage_prefix=cfg.get("passage_prefix", ""),
    )


def needs_postgres(cfg: dict[str, Any]) -> bool:
    return cfg.get("lexical") == "pg_fts" or cfg.get("vectors") == "pgvector"


def build_retriever(
    chunks: list[Chunk],
    cfg: dict[str, Any],
    clauses: list[Clause] | None = None,
    store: PgStore | None = None,
    index_name: str | None = None,
) -> Retriever:
    """In-memory by default; `lexical: pg_fts` / `vectors: pgvector` read the store's index."""
    if needs_postgres(cfg) and (store is None or index_name is None):
        raise ValueError("this retrieval config reads Postgres: pass store and index_name")

    def lexical() -> Retriever:
        if cfg.get("lexical", "bm25") == "pg_fts":
            assert store is not None and index_name is not None
            return PgFullTextRetriever(store, index_name, chunks)
        return BM25Retriever(chunks)

    def dense() -> Retriever:
        embedder = build_embedder(cfg["embedder"])
        if cfg.get("vectors", "memory") == "pgvector":
            assert store is not None and index_name is not None
            return PgVectorRetriever(store, index_name, chunks, embedder)
        return DenseRetriever(chunks, embedder)

    method = cfg["method"]
    retriever: Retriever
    if method == "bm25":
        retriever = lexical()
    elif method == "dense":
        retriever = dense()
    elif method == "hybrid":
        retriever = HybridRetriever(
            [lexical(), dense()], rrf_k=cfg.get("rrf_k", 60), depth=cfg.get("depth", 50)
        )
    else:
        raise ValueError(f"unknown retrieval method {method!r}")
    rerank = cfg.get("reranker") or {}
    if rerank.get("enabled"):
        retriever = RerankedRetriever(retriever, _scorer(rerank["model"]), rerank.get("depth", 50))
    expand = cfg.get("expand") or {}
    if expand.get("enabled"):
        if clauses is None:
            raise ValueError("cross-reference expansion needs the parsed clauses")
        retriever = CrossRefExpander(retriever, chunks, clauses, top_n=expand.get("top_n", 3))
    return retriever
