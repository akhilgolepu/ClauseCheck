"""FastAPI app: health, search over the evaluated retrieval pipeline, clause lookup."""

from typing import Annotated

import psycopg
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, Field

from api.service import SearchService, ServiceUnavailable, get_service
from core.settings import Settings, get_settings

app = FastAPI(
    title="ClauseCheck",
    version="0.1.0",
    description="Research prototype. Not compliance advice.",
)

Service = Annotated[SearchService, Depends(get_service)]


def _database_status(database_url: str) -> str:
    try:
        with psycopg.connect(database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
    except psycopg.Error:
        return "unavailable"
    return "ok"


@app.get("/health")
def health(settings: Annotated[Settings, Depends(get_settings)]) -> dict[str, str]:
    # Liveness stays 200 when the database is down; the field reports it separately.
    return {"status": "ok", "database": _database_status(settings.database_url)}


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=10, ge=1, le=50)
    doc_ids: list[str] | None = Field(default=None, description="Only these documents")


class Passage(BaseModel):
    rank: int
    chunk_id: str
    doc_id: str
    clause_ids: list[str]
    header: str
    text: str
    score: float


class SearchResponse(BaseModel):
    query: str
    index: str
    corpus_version: str | None
    passages: list[Passage]


@app.post("/search")
def search(request: SearchRequest, service: Service) -> SearchResponse:
    try:
        hits = service.search(request.query, request.k, request.doc_ids)
    except ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return SearchResponse(
        query=request.query,
        index=service.index_name,
        corpus_version=service.corpus_version,
        passages=[
            Passage(
                rank=i,
                chunk_id=h.chunk.chunk_id,
                doc_id=h.chunk.doc_id,
                clause_ids=h.chunk.clause_ids,
                header=h.chunk.header,
                text=h.chunk.text,
                score=round(h.score, 6),
            )
            for i, h in enumerate(hits, start=1)
        ],
    )


class ClauseResponse(BaseModel):
    doc_id: str
    clause_id: str
    version: str
    title: str | None
    section_path: list[str]
    text: str
    cross_refs: list[str]
    page: int | None


@app.get("/clauses/{doc_id}/{clause_id:path}")
def get_clause(doc_id: str, clause_id: str, service: Service) -> ClauseResponse:
    """Source text for a citation; clause IDs may contain '/', e.g. glossary terms."""
    try:
        clause = service.clause(doc_id, clause_id)
    except ServiceUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    if clause is None:
        raise HTTPException(status_code=404, detail=f"no clause {doc_id}:{clause_id}")
    return ClauseResponse(
        doc_id=clause.doc_id,
        clause_id=clause.clause_id,
        version=clause.version,
        title=clause.title,
        section_path=clause.section_path,
        text=clause.text,
        cross_refs=clause.cross_refs,
        page=clause.page,
    )
