"""Dense retrieval: sentence-transformer embeddings, exact cosine search.

The corpus is a few hundred chunks, so exact search over a normalised matrix
is fast and deterministic; pgvector does the same job when serving.
Passage embeddings are cached on disk per model, keyed by text hash, so the
ablation grid doesn't re-embed the corpus for every configuration.
"""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from core.settings import PROJECT_ROOT
from ingest.chunking import Chunk
from retrieval.base import Hit

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "embeddings"


class Encoder(Protocol):
    def encode(self, texts: list[str]) -> np.ndarray:
        """Unit-normalised embeddings, one row per text."""
        ...


class SentenceTransformerEncoder:
    def __init__(self, model: str, device: str | None = None, batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model, device=device)
        self.batch_size = batch_size

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors: np.ndarray = self.model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return vectors.astype(np.float32)


class Embedder:
    """Adds model-specific query/passage prefixes and a disk cache for passages."""

    def __init__(
        self,
        encoder: Encoder,
        model_name: str,
        query_prefix: str = "",
        passage_prefix: str = "",
        cache_dir: Path | None = CACHE_DIR,
    ) -> None:
        self.encoder = encoder
        self.query_prefix = query_prefix
        self.passage_prefix = passage_prefix
        safe = model_name.replace("/", "__")
        self.cache_path = cache_dir / f"{safe}.npz" if cache_dir else None
        self._cache: dict[str, np.ndarray] = {}
        if self.cache_path and self.cache_path.is_file():
            with np.load(self.cache_path) as data:
                self._cache = {k: data[k] for k in data.files}

    def _key(self, text: str) -> str:
        return hashlib.sha256((self.passage_prefix + text).encode()).hexdigest()

    def passages(self, texts: list[str]) -> np.ndarray:
        missing = [t for t in dict.fromkeys(texts) if self._key(t) not in self._cache]
        if missing:
            vectors = self.encoder.encode([self.passage_prefix + t for t in missing])
            self._cache |= {self._key(t): v for t, v in zip(missing, vectors, strict=True)}
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                # numpy's stubs type **kwds as savez's bool flag; name=array pairs are valid
                np.savez(self.cache_path, **self._cache)  # type: ignore[arg-type]
        return np.stack([self._cache[self._key(t)] for t in texts])

    def query(self, text: str) -> np.ndarray:
        return self.encoder.encode([self.query_prefix + text])[0]


class DenseRetriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.passages([c.index_text for c in chunks])

    def search(self, query: str, k: int = 10) -> list[Hit]:
        scores = self.matrix @ self.embedder.query(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [Hit(self.chunks[int(i)], float(scores[i])) for i in order]
