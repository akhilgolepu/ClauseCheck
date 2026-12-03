"""Build chunks and a retriever from a config dict.

The eval runner, the ablation grid and the API all build retrieval here, so
what is evaluated is what is served. Config shape (see configs/retrieval.yaml):

    chunking:  {strategy: fixed | clause, max_tokens, overlap_tokens, headers}
    retrieval: {method: bm25 | dense | hybrid, rrf_k, depth,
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
from retrieval.rerank import CrossEncoderScorer, RerankedRetriever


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


def _dense(chunks: list[Chunk], cfg: dict[str, Any]) -> DenseRetriever:
    model = cfg["model"]
    embedder = Embedder(
        _encoder(model),
        model,
        query_prefix=cfg.get("query_prefix", ""),
        passage_prefix=cfg.get("passage_prefix", ""),
    )
    return DenseRetriever(chunks, embedder)


def build_retriever(
    chunks: list[Chunk], cfg: dict[str, Any], clauses: list[Clause] | None = None
) -> Retriever:
    method = cfg["method"]
    retriever: Retriever
    if method == "bm25":
        retriever = BM25Retriever(chunks)
    elif method == "dense":
        retriever = _dense(chunks, cfg["embedder"])
    elif method == "hybrid":
        retriever = HybridRetriever(
            [BM25Retriever(chunks), _dense(chunks, cfg["embedder"])],
            rrf_k=cfg.get("rrf_k", 60),
            depth=cfg.get("depth", 50),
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
