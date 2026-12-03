"""Hybrid retrieval by reciprocal rank fusion (RRF).

RRF combines rankings, not scores, so BM25 scores and cosine similarities need
no calibration against each other: score(chunk) = sum over lists of
1 / (rrf_k + rank), with rank starting at 1.
"""

from retrieval.base import Hit, Retriever


def reciprocal_rank_fusion(rankings: list[list[Hit]], rrf_k: int = 60) -> list[Hit]:
    fused: dict[str, float] = {}
    chunks = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            cid = hit.chunk.chunk_id
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
            chunks[cid] = hit.chunk
    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    return [Hit(chunks[cid], fused[cid]) for cid in order]


class HybridRetriever:
    def __init__(self, retrievers: list[Retriever], rrf_k: int = 60, depth: int = 50) -> None:
        self.retrievers = retrievers
        self.rrf_k = rrf_k
        self.depth = depth  # how deep each list goes before fusing

    def search(self, query: str, k: int = 10) -> list[Hit]:
        rankings = [r.search(query, max(k, self.depth)) for r in self.retrievers]
        return reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
