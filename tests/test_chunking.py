from ingest.chunking import (
    clause_chunks,
    clause_keys,
    covers,
    fixed_size_chunks,
    render_document,
)
from ingest.schema import Clause


def _clause(clause_id: str, text: str, title: str | None = None) -> Clause:
    return Clause(
        doc_id="D",
        version="v1",
        effective_date=None,
        section_path=["1 Top"],
        clause_id=clause_id,
        title=title,
        text=text,
    )


CLAUSES = [
    _clause("1.1", "Alpha requirement. " * 40, "First"),
    _clause("1.2", "Beta requirement. " * 5, "Second"),
    _clause("2:Term", "A defined term.", "Term"),
]


def test_render_keeps_exact_clause_spans() -> None:
    text, spans = render_document(CLAUSES)
    assert text.startswith("1 Top\n")
    start, end = spans["D:1.2"]
    assert text[start:end] == "1.2 Second\n" + CLAUSES[1].text
    start, end = spans["D:2:Term"]
    assert text[start:end] == "Term: A defined term."


def test_fixed_chunks_tile_the_document_and_respect_token_limit() -> None:
    text, _ = render_document(CLAUSES)
    chunks = fixed_size_chunks(CLAUSES, max_tokens=50)
    assert len(chunks) > 1
    assert "".join(c.text for c in chunks) == text
    assert all(c.end == n.start for c, n in zip(chunks, chunks[1:], strict=False))
    assert all(c.chunk_id.startswith("D#fixed-") for c in chunks)


def test_chunk_covers_a_clause_only_with_enough_overlap() -> None:
    assert covers((0, 100), (10, 60))  # whole clause inside the chunk
    assert covers((0, 100), (50, 110))  # 50 of 60 chars
    assert not covers((0, 100), (90, 200))  # 10 of 110 chars
    assert covers((0, 1000), (600, 5000))  # 400 chars of a long clause


def test_ecfr_subparagraphs_get_their_own_spans() -> None:
    clause = Clause(
        doc_id="CFR",
        version="v1",
        effective_date=None,
        section_path=["§ 1.3 Definitions"],
        clause_id="1.3(b)",
        title="Definitions",
        text="(b) Terms:\n(1) Act means the act.\n(2) Agency means FDA.",
    )
    text, spans = render_document([clause])
    start, end = spans["CFR:1.3(b)(2)"]
    assert text[start:end] == "(2) Agency means FDA."
    start, end = spans["CFR:1.3(b)(1)"]
    assert text[start:end] == "(1) Act means the act."
    assert "D:1.1(1)" not in render_document(CLAUSES)[1]  # PDF clause IDs get no sub-spans
    assert clause_keys([clause]) == {"CFR:1.3(b)", "CFR:1.3(b)(1)", "CFR:1.3(b)(2)"}


def test_clause_chunks_one_per_clause_with_exact_text() -> None:
    text, spans = render_document(CLAUSES)
    chunks = clause_chunks(CLAUSES, max_tokens=1000, headers=False)
    assert [c.chunk_id for c in chunks] == ["D:1.1", "D:1.2", "D:2:Term"]
    for chunk in chunks:
        start, end = spans[chunk.chunk_id]
        assert chunk.text == text[start:end].strip()  # pieces are trimmed at the edges
        assert chunk.chunk_id in chunk.clause_ids
        assert chunk.header == ""
        assert chunk.index_text == chunk.text


def test_oversize_clause_splits_at_line_boundaries_within_the_limit() -> None:
    long = Clause(
        doc_id="CFR",
        version="v1",
        effective_date=None,
        section_path=["§ 1.3 Definitions"],
        clause_id="1.3(b)",
        title="Definitions",
        text="(b) Terms:\n"
        + "\n".join(f"({i}) Term {i} means " + "word " * 30 for i in range(1, 9)),
    )
    text, spans = render_document([long])
    chunks = clause_chunks([long], max_tokens=80, headers=False)
    assert len(chunks) > 1
    assert all(c.n_tokens <= 80 for c in chunks)
    assert [c.chunk_id for c in chunks] == [f"CFR:1.3(b)#{i}" for i in range(len(chunks))]
    # pieces tile the clause, and every split falls at a line start
    start, end = spans["CFR:1.3(b)"]
    assert text[start : chunks[0].start].strip() == "" and text[chunks[-1].end : end].strip() == ""
    for a, b in zip(chunks, chunks[1:], strict=False):
        assert text[a.end : b.start].strip() == ""
        assert text[b.start] == "("
    # each sub-paragraph is covered by the piece that holds it
    assert any("CFR:1.3(b)(5)" in c.clause_ids for c in chunks)


def test_headers_name_document_and_section_and_count_toward_tokens() -> None:
    bare = clause_chunks(CLAUSES, max_tokens=1000, headers=False)
    headed = clause_chunks(CLAUSES, max_tokens=1000, headers=True, doc_title="Doc D")
    assert headed[1].header == "Doc D > 1 Top"
    assert headed[1].index_text == "Doc D > 1 Top\n" + headed[1].text
    assert headed[1].text == bare[1].text  # spans and coverage don't change
    assert headed[1].n_tokens > bare[1].n_tokens


def test_small_clause_is_covered_by_the_chunk_containing_it() -> None:
    chunks = fixed_size_chunks(CLAUSES, max_tokens=50)
    holding = [c for c in chunks if "D:2:Term" in c.clause_ids]
    assert len(holding) == 1
    assert "A defined term." in holding[0].text
