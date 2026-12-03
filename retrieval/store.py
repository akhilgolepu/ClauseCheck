"""Postgres store: documents, clauses and chunks, with pgvector embeddings and full text.

Each retrieval config is loaded as a named index (its chunks plus, for dense or
hybrid configs, their embeddings), so several chunkings can live side by side.
The schema is created idempotently. Full-text search uses Postgres's `english`
configuration with OR semantics: a natural-language question rarely has every
term in one clause, so the AND default would match almost nothing.
"""

import json
import re
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from ingest.chunking import Chunk
from ingest.schema import Clause

SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS documents (
    doc_id          text PRIMARY KEY,
    title           text NOT NULL,
    corpus          text NOT NULL DEFAULT 'regulation',  -- regulation | sop (FR-RET-5)
    version         text,
    effective_date  text,
    source_url      text,
    sha256          text,
    corpus_version  text
);

CREATE TABLE IF NOT EXISTS clauses (
    key           text PRIMARY KEY,                 -- "21CFR11:11.10(e)"
    doc_id        text NOT NULL REFERENCES documents ON DELETE CASCADE,
    clause_id     text NOT NULL,
    ord           int  NOT NULL,
    title         text,
    section_path  text[] NOT NULL,
    text          text NOT NULL,
    cross_refs    text[] NOT NULL,
    page          int,
    UNIQUE (doc_id, clause_id)
);

CREATE TABLE IF NOT EXISTS retrieval_indexes (
    index_name      text PRIMARY KEY,
    config          jsonb NOT NULL,
    embed_model     text,
    corpus_version  text,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS chunks (
    index_name  text NOT NULL REFERENCES retrieval_indexes ON DELETE CASCADE,
    chunk_id    text NOT NULL,
    ord         int  NOT NULL,
    doc_id      text NOT NULL REFERENCES documents ON DELETE CASCADE,
    header      text NOT NULL,
    text        text NOT NULL,
    start_char  int  NOT NULL,
    end_char    int  NOT NULL,
    clause_ids  text[] NOT NULL,
    n_tokens    int  NOT NULL,
    embedding   vector,
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', header || ' ' || text)) STORED,
    PRIMARY KEY (index_name, chunk_id)
);

CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
"""


def or_query(text: str) -> str:
    """'Who signs a batch?' -> 'Who or signs or a or batch' for websearch_to_tsquery."""
    return " or ".join(re.findall(r"[A-Za-z0-9]+", text))


class PgStore:
    def __init__(self, conn: psycopg.Connection) -> None:
        self.conn = conn

    @classmethod
    def connect(cls, url: str, timeout_s: int = 5) -> "PgStore":
        # Autocommit, so each `with conn.transaction()` block is a real transaction.
        # Otherwise the first plain query opens an implicit transaction and every later
        # block becomes an uncommitted savepoint inside it, rolled back on close.
        return cls(psycopg.connect(url, connect_timeout=timeout_s, autocommit=True))

    def init_schema(self) -> None:
        with self.conn.transaction():
            self.conn.execute(SCHEMA)
        register_vector(self.conn)

    # -- loading ---------------------------------------------------------------

    def load_corpus(self, documents: list[dict[str, Any]], clauses: list[Clause]) -> None:
        """Replace documents and clauses (chunk indexes referencing them go too)."""
        with self.conn.transaction():
            for doc in documents:
                self.conn.execute(
                    """INSERT INTO documents (doc_id, title, corpus, version, effective_date,
                                              source_url, sha256, corpus_version)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                       ON CONFLICT (doc_id) DO UPDATE SET title = EXCLUDED.title,
                         corpus = EXCLUDED.corpus, version = EXCLUDED.version,
                         effective_date = EXCLUDED.effective_date,
                         source_url = EXCLUDED.source_url, sha256 = EXCLUDED.sha256,
                         corpus_version = EXCLUDED.corpus_version""",
                    (
                        doc["doc_id"],
                        doc["title"],
                        doc.get("corpus", "regulation"),
                        doc.get("version"),
                        doc.get("effective_date"),
                        doc.get("source_url"),
                        doc.get("sha256"),
                        doc.get("corpus_version"),
                    ),
                )
            doc_ids = sorted({c.doc_id for c in clauses})
            self.conn.execute("DELETE FROM clauses WHERE doc_id = ANY(%s)", (doc_ids,))
            with self.conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO clauses (key, doc_id, clause_id, ord, title, section_path,
                                            text, cross_refs, page)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (
                            c.key,
                            c.doc_id,
                            c.clause_id,
                            i,
                            c.title,
                            c.section_path,
                            c.text,
                            c.cross_refs,
                            c.page,
                        )
                        for i, c in enumerate(clauses)
                    ],
                )

    def load_index(
        self,
        index_name: str,
        config: dict[str, Any],
        chunks: list[Chunk],
        embeddings: np.ndarray | None,
        embed_model: str | None,
        corpus_version: str | None,
    ) -> None:
        """Replace one named index's chunks (and embeddings, if given)."""
        if embeddings is not None and len(embeddings) != len(chunks):
            raise ValueError("one embedding per chunk")
        with self.conn.transaction():
            self.conn.execute("DELETE FROM retrieval_indexes WHERE index_name = %s", (index_name,))
            self.conn.execute(
                """INSERT INTO retrieval_indexes (index_name, config, embed_model, corpus_version)
                   VALUES (%s, %s, %s, %s)""",
                (index_name, json.dumps(config), embed_model, corpus_version),
            )
            with self.conn.cursor() as cur:
                cur.executemany(
                    """INSERT INTO chunks (index_name, chunk_id, ord, doc_id, header, text,
                                           start_char, end_char, clause_ids, n_tokens, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                    [
                        (
                            index_name,
                            c.chunk_id,
                            i,
                            c.doc_id,
                            c.header,
                            c.text,
                            c.start,
                            c.end,
                            c.clause_ids,
                            c.n_tokens,
                            None if embeddings is None else embeddings[i],
                        )
                        for i, c in enumerate(chunks)
                    ],
                )

    # -- reading ---------------------------------------------------------------

    def index_config(self, index_name: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT config FROM retrieval_indexes WHERE index_name = %s", (index_name,)
        ).fetchone()
        return row[0] if row else None

    def chunks(self, index_name: str) -> list[Chunk]:
        rows = self.conn.execute(
            """SELECT chunk_id, doc_id, text, start_char, end_char, clause_ids, n_tokens, header
               FROM chunks WHERE index_name = %s ORDER BY ord""",
            (index_name,),
        ).fetchall()
        return [Chunk(r[0], r[1], r[2], r[3], r[4], list(r[5]), r[6], r[7]) for r in rows]

    def clauses(self, doc_ids: list[str] | None = None) -> list[Clause]:
        """Clauses in document order; version and effective date come from the document row."""
        rows = self.conn.execute(
            """SELECT c.doc_id, d.version, d.effective_date, c.section_path, c.clause_id,
                      c.title, c.text, c.cross_refs, c.page
               FROM clauses c JOIN documents d USING (doc_id)
               WHERE %s::text[] IS NULL OR c.doc_id = ANY(%s)
               ORDER BY c.doc_id, c.ord""",
            (doc_ids, doc_ids),
        ).fetchall()
        return [
            Clause(r[0], r[1] or "", r[2], list(r[3]), r[4], r[5], r[6], list(r[7]), r[8])
            for r in rows
        ]

    def clause(self, doc_id: str, clause_id: str) -> Clause | None:
        found = [c for c in self.clauses([doc_id]) if c.clause_id == clause_id]
        return found[0] if found else None

    def fts(
        self, index_name: str, query: str, k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """(chunk_id, ts_rank_cd) for chunks matching any query term, best first."""
        terms = or_query(query)
        if not terms:
            return []
        rows = self.conn.execute(
            """SELECT chunk_id, ts_rank_cd(tsv, q) AS score
               FROM chunks, websearch_to_tsquery('english', %s) AS q
               WHERE index_name = %s AND tsv @@ q
                 AND (%s::text[] IS NULL OR doc_id = ANY(%s))
               ORDER BY score DESC, chunk_id
               LIMIT %s""",
            (terms, index_name, doc_ids, doc_ids, k),
        ).fetchall()
        return [(r[0], float(r[1])) for r in rows]

    def dense(
        self, index_name: str, vector: np.ndarray, k: int, doc_ids: list[str] | None = None
    ) -> list[tuple[str, float]]:
        """(chunk_id, cosine similarity), best first; exact search."""
        rows = self.conn.execute(
            """SELECT chunk_id, 1 - (embedding <=> %s) AS score
               FROM chunks
               WHERE index_name = %s AND embedding IS NOT NULL
                 AND (%s::text[] IS NULL OR doc_id = ANY(%s))
               ORDER BY embedding <=> %s, chunk_id
               LIMIT %s""",
            (vector, index_name, doc_ids, doc_ids, vector, k),
        ).fetchall()
        return [(r[0], float(r[1])) for r in rows]
