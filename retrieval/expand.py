"""Cross-reference expansion: follow the links of the top hits (PRD FR-RET-4).

A clause that says "in accordance with § 11.2" or "see ICH Q10, Section 1.6.1"
is often retrieved while the clause it points to is not. For each of the top
`top_n` hits, the chunks of the clauses it references are inserted right after
it. Inserted chunks use the citing hit's score, so they never outrank it.
Document-level references ("ICH Q9") are too broad to follow and are skipped.
Expanded chunks cost tokens like any other, so the token-budget metrics show
whether following links is worth it.
"""

from ingest.chunking import Chunk
from ingest.schema import Clause
from retrieval.base import Hit, Retriever


def _full_key(clause: Clause, ref: str, doc_ids: set[str]) -> str | None:
    """'11.10' -> '21CFR11:11.10'; 'ICH-Q10:1.6.1' stays; a bare document ID -> None."""
    if ref in doc_ids:
        return None  # a whole document: too broad to follow
    if ref.split(":")[0] in doc_ids:
        return ref  # already a key in another document
    return f"{clause.doc_id}:{ref}"


def _clause_key(chunk: Chunk) -> str:
    return chunk.chunk_id.split("#")[0]


class CrossRefExpander:
    def __init__(
        self,
        retriever: Retriever,
        chunks: list[Chunk],
        clauses: list[Clause],
        top_n: int = 3,
        per_ref: int = 1,
    ) -> None:
        self.retriever = retriever
        self.top_n = top_n
        self.per_ref = per_ref  # chunks taken per reference (a section ref can match many)
        doc_ids = {c.doc_id for c in clauses}
        self.refs: dict[str, list[str]] = {}
        for clause in clauses:
            keys = [_full_key(clause, r, doc_ids) for r in clause.cross_refs]
            self.refs[clause.key] = [k for k in keys if k]
        self.by_key: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            self.by_key.setdefault(_clause_key(chunk), []).append(chunk)

    def _targets(self, key: str) -> list[Chunk]:
        """Chunks for a clause key, or for the first clauses of a section key."""
        if key in self.by_key:
            return self.by_key[key][: self.per_ref]
        prefixed = [
            c
            for k, cs in self.by_key.items()
            if k.startswith((key + ".", key + "(", key + ":"))
            for c in cs
        ]
        return prefixed[: self.per_ref]

    def search(self, query: str, k: int = 10) -> list[Hit]:
        hits = self.retriever.search(query, k)
        out: list[Hit] = []
        seen: set[str] = set()
        for rank, hit in enumerate(hits):
            if hit.chunk.chunk_id in seen:
                continue
            out.append(hit)
            seen.add(hit.chunk.chunk_id)
            if rank >= self.top_n:
                continue
            for ref in self.refs.get(_clause_key(hit.chunk), []):
                for target in self._targets(ref):
                    if target.chunk_id not in seen:
                        out.append(Hit(target, hit.score))
                        seen.add(target.chunk_id)
        return out[:k]
