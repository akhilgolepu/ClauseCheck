import pytest

from eval import candidates as cand_mod
from eval.candidates import NEAR_MISSES, _evidence, candidates, cross_ref_links
from eval.dataset import EvalItem
from ingest.chunking import clause_keys
from ingest.parse import PARSED_DIR, load_corpus
from ingest.schema import Clause


def _clause(doc: str, cid: str, text: str, refs: list[str]) -> Clause:
    return Clause(
        doc_id=doc,
        version="v",
        effective_date=None,
        section_path=[],
        clause_id=cid,
        title=None,
        text=text,
        cross_refs=refs,
    )


DOCS = {"21CFR11", "ICH-Q9R1", "ICH-Q10"}


@pytest.mark.parametrize(
    "doc,cid,text,ref",
    [
        ("21CFR11", "11.30", "shall include those identified in § 11.10, as appropriate", "11.10"),
        ("21CFR11", "11.50(b)", "items in paragraphs (a)(1), (a)(2) of this section", "11.50(a)"),
        ("ICH-Q9R1", "5.3", "knowledge (see ICH Q10, Section 1.6.1). All", "ICH-Q10:1.6.1"),
        ("ICH-Q9R1", "6.1", "mechanisms (See Section 2.7 of ICH Q10). When", "ICH-Q10:2.7"),
        ("ICH-Q9R1", "4.6", "risk acceptance decisions (section 4.4).", "4.4"),
        ("ICH-Q9R1", "II.9", "packaging and testing) (see Annex II.4); To", "II.4"),
        ("ICH-Q10", "1.6.2", "ICH Q9 provides principles", "ICH-Q9R1"),
    ],
)  # fmt: skip
def test_evidence_quotes_the_referencing_text(doc: str, cid: str, text: str, ref: str) -> None:
    quote = _evidence(_clause(doc, cid, text, [ref]), ref, DOCS)
    assert quote is not None and quote.startswith("…")


def test_evidence_is_none_when_the_text_does_not_make_the_reference() -> None:
    assert _evidence(_clause("ICH-Q9R1", "4.6", "no pointer here", ["4.4"]), "4.4", DOCS) is None


def _item(iid: str, gold: list[str]) -> EvalItem:
    return EvalItem(iid, "dev", "q", "cross_ref", True, gold, "a")


def test_links_resolve_mark_dev_use_and_sort_ich_first() -> None:
    clauses = [
        _clause("21CFR11", "11.1(d)", "in accordance with § 11.2, unless", ["11.2"]),
        _clause("21CFR11", "11.2(a)", "a", []),
        _clause("21CFR11", "11.2(b)", "b", []),
        _clause("ICH-Q9R1", "5.3", "(see ICH Q10, Section 1.6.1)", ["ICH-Q10", "ICH-Q10:1.6.1"]),
        _clause("ICH-Q10", "1.6.1", "k", []),
    ]
    links = cross_ref_links(clauses, [_item("d1", ["21CFR11:11.1(d)", "21CFR11:11.2(a)"])])
    assert [(lk.source, lk.target, lk.level) for lk in links] == [
        ("ICH-Q9R1:5.3", "ICH-Q10:1.6.1", "clause"),
        ("ICH-Q9R1:5.3", "ICH-Q10", "document"),
        ("21CFR11:11.1(d)", "21CFR11:11.2", "section"),
    ]
    assert links[2].resolved == ["21CFR11:11.2(a)", "21CFR11:11.2(b)"]
    assert links[2].used_by == ["d1"]
    assert links[0].used_by == []


def test_candidates_skip_used_and_document_links(monkeypatch: pytest.MonkeyPatch) -> None:
    clauses = [
        _clause("ICH-Q9R1", "5.3", "(see ICH Q10, Section 1.6.1)", ["ICH-Q10", "ICH-Q10:1.6.1"]),
        _clause("ICH-Q10", "1.6.1", "k", []),
    ]
    monkeypatch.setattr(cand_mod, "NEAR_MISSES", [("topic", ["ICH-Q10:1.6.1"], ["x"])])
    out = candidates(cross_ref_links(clauses, []), clause_keys(clauses))
    assert [(c.type, c.clauses) for c in out] == [
        ("cross_ref", ["ICH-Q9R1:5.3", "ICH-Q10:1.6.1"]),
        ("unanswerable", ["ICH-Q10:1.6.1"]),
    ]
    monkeypatch.setattr(cand_mod, "NEAR_MISSES", [("topic", ["ICH-Q10:9.9"], ["x"])])
    with pytest.raises(ValueError, match="unknown clauses"):
        candidates([], clause_keys(clauses))


@pytest.mark.skipif(
    not any(PARSED_DIR.glob("*.jsonl")), reason="corpus not parsed (run `make ingest`)"
)
def test_real_corpus_links_all_have_evidence_and_near_misses_exist() -> None:
    clauses = load_corpus()
    links = cross_ref_links(clauses, [])
    assert all(link.evidence for link in links)
    keys = clause_keys(clauses)
    assert all(k in keys for _, near, _ in NEAR_MISSES for k in near)
    assert all(probes for _, _, probes in NEAR_MISSES)
