"""Cross-encoder reranking of a first-stage candidate list.

The reranker reads query and passage together, so it is slower but sharper
than either first stage. Its score (sigmoid of the logit, 0-1) is also what
the Phase 3 abstention threshold is tuned on.
"""

import math
from typing import Protocol

from retrieval.base import Hit, Retriever


class PairScorer(Protocol):
    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        """One relevance logit per (query, passage) pair."""
        ...


class CrossEncoderScorer:
    def __init__(
        self, model: str, device: str | None = None, max_length: int = 512, batch_size: int = 32
    ) -> None:
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model, device=device, max_length=max_length)
        self.batch_size = batch_size

    def score(self, pairs: list[tuple[str, str]]) -> list[float]:
        import torch

        # activation_fn=None would fall back to the model's Sigmoid; ask for raw logits.
        logits = self.model.predict(
            pairs,
            batch_size=self.batch_size,
            show_progress_bar=False,
            activation_fn=torch.nn.Identity(),
        )
        return [float(x) for x in logits]


class RerankedRetriever:
    def __init__(self, first_stage: Retriever, scorer: PairScorer, depth: int = 50) -> None:
        self.first_stage = first_stage
        self.scorer = scorer
        self.depth = depth  # candidates the cross-encoder reads per query

    def search(self, query: str, k: int = 10) -> list[Hit]:
        candidates = self.first_stage.search(query, max(k, self.depth))
        if not candidates:
            return []
        logits = self.scorer.score([(query, h.chunk.index_text) for h in candidates])
        scored = [
            Hit(h.chunk, 1.0 / (1.0 + math.exp(-logit)))
            for h, logit in zip(candidates, logits, strict=True)
        ]
        scored.sort(key=lambda h: (-h.score, h.chunk.chunk_id))
        return scored[:k]
