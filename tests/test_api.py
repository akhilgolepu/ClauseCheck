"""API contract tests with a fake service (no database or models needed)."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.service import ServiceUnavailable, get_service
from ingest.chunking import Chunk
from ingest.schema import Clause
from retrieval.base import Hit

CHUNK = Chunk(
    "21CFR11:11.10(e)",
    "21CFR11",
    "(e) Use of secure ...",
    0,
    21,
    ["21CFR11:11.10(e)"],
    30,
    "Part 11 > § 11.10",
)
CLAUSE = Clause(
    "ICH-Q9R1", "Step 4", None, ["7 Definitions"], "7:Harm", "Harm", "Damage to health.", [], 16
)
GLOSSARY = Clause(
    "EUGMP-A11",
    "2011",
    None,
    [],
    "Glossary:Bespoke/Customized computerised system",
    "B",
    "x",
    [],
    5,
)


class FakeService:
    index_name = "test-index"
    corpus_version = "cv"

    def __init__(self, down: bool = False) -> None:
        self.down = down
        self.calls: list[tuple] = []

    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[Hit]:
        if self.down:
            raise ServiceUnavailable("index 'test-index' not loaded: run `make index`")
        self.calls.append((query, k, doc_ids))
        return [Hit(CHUNK, 0.91)]

    def clause(self, doc_id: str, clause_id: str) -> Clause | None:
        if self.down:
            raise ServiceUnavailable("database unavailable")
        return {c.key: c for c in (CLAUSE, GLOSSARY)}.get(f"{doc_id}:{clause_id}")


@pytest.fixture
def client() -> Iterator[tuple[TestClient, FakeService]]:
    fake = FakeService()
    app.dependency_overrides[get_service] = lambda: fake
    try:
        yield TestClient(app), fake
    finally:
        app.dependency_overrides.clear()


def test_search_returns_ranked_passages_with_clause_ids(client: tuple) -> None:
    http, fake = client
    response = http.post("/search", json={"query": "audit trails", "k": 3, "doc_ids": ["21CFR11"]})
    assert response.status_code == 200
    body = response.json()
    assert body["index"] == "test-index" and body["corpus_version"] == "cv"
    assert body["passages"][0] | {"text": None} == {
        "rank": 1,
        "chunk_id": "21CFR11:11.10(e)",
        "doc_id": "21CFR11",
        "clause_ids": ["21CFR11:11.10(e)"],
        "header": "Part 11 > § 11.10",
        "text": None,
        "score": 0.91,
    }
    assert fake.calls == [("audit trails", 3, ["21CFR11"])]


@pytest.mark.parametrize(
    "payload", [{"query": ""}, {"query": "x", "k": 0}, {"query": "x", "k": 51}, {}]
)
def test_search_rejects_bad_requests(client: tuple, payload: dict) -> None:
    http, _ = client
    assert http.post("/search", json=payload).status_code == 422


def test_clause_lookup_including_ids_with_slashes(client: tuple) -> None:
    http, _ = client
    body = http.get("/clauses/ICH-Q9R1/7:Harm").json()
    assert body["text"] == "Damage to health." and body["version"] == "Step 4"
    slash = http.get("/clauses/EUGMP-A11/Glossary:Bespoke/Customized computerised system")
    assert slash.status_code == 200
    assert http.get("/clauses/ICH-Q9R1/9.9").status_code == 404


def test_unavailable_store_or_index_is_a_503_with_the_fix() -> None:
    app.dependency_overrides[get_service] = lambda: FakeService(down=True)
    try:
        http = TestClient(app)
        response = http.post("/search", json={"query": "x"})
        assert response.status_code == 503
        assert "make index" in response.json()["detail"]
        assert http.get("/clauses/ICH-Q9R1/7:Harm").status_code == 503
    finally:
        app.dependency_overrides.clear()


class FakeStore:
    def __init__(self, stored: dict | None) -> None:
        self.stored = stored

    def index_config(self, name: str) -> dict | None:
        return self.stored

    def chunks(self, name: str) -> list[Chunk]:
        return [CHUNK]

    def clauses(self) -> list[Clause]:
        return [CLAUSE]


CONFIG = {
    "name": "idx",
    "chunking": {"strategy": "clause"},
    "retrieval": {"method": "bm25", "reranker": {"enabled": False}},
}


def test_service_refuses_missing_or_stale_index_and_serves_a_current_one() -> None:
    from api.service import SearchService
    from retrieval.load import index_signature

    service = SearchService(CONFIG, "postgresql://unused")
    service._store = FakeStore(None)  # type: ignore[assignment]
    with pytest.raises(ServiceUnavailable, match="not loaded"):
        service.search("audit", 3)
    service._store = FakeStore({"chunking": {"strategy": "fixed"}})  # type: ignore[assignment]
    with pytest.raises(ServiceUnavailable, match="stale"):
        service.search("audit", 3)
    current = index_signature(CONFIG, service.corpus_version)
    service._store = FakeStore(current)  # type: ignore[assignment]
    assert [h.chunk.chunk_id for h in service.search("secure use", 3)] == ["21CFR11:11.10(e)"]
    assert service.search("secure use", 3, doc_ids=["ICH-Q10"]) == []
