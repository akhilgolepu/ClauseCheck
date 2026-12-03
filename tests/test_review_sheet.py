import pytest

from core.settings import PROJECT_ROOT
from eval.dataset import load_items
from eval.review_sheet import build_candidate_sheet, build_sheet
from ingest.parse import PARSED_DIR, load_corpus


@pytest.mark.skipif(
    not any(PARSED_DIR.glob("*.jsonl")), reason="corpus not parsed (run `make ingest`)"
)
def test_sheet_lists_every_item_with_gold_text_and_source() -> None:
    items = load_items(PROJECT_ROOT / "data" / "eval" / "dev.jsonl")
    sheet = build_sheet(items, load_corpus(), "dev")
    assert all(f"{i.id} · {i.type}" in sheet for i in items)
    # a sub-paragraph gold key shows only its own text, with an eCFR link
    assert "> (4) Closed system means an environment" in sheet
    assert "> (5) Digital signature means" not in sheet
    assert "https://www.ecfr.gov/on/" in sheet
    assert "PDF page" in sheet
    # unanswerable items show their corpus grep, including empty results
    assert "- `blockchain`: no hits" in sheet
    assert "`ICH-Q9R1:5.2`" in sheet  # d050's 'residual' near miss


@pytest.mark.skipif(
    not any(PARSED_DIR.glob("*.jsonl")), reason="corpus not parsed (run `make ingest`)"
)
def test_candidate_sheet_shows_topics_clauses_and_grep_but_no_answers() -> None:
    cands = [
        {
            "id": "cx001",
            "type": "cross_ref",
            "topic": "t",
            "clauses": ["ICH-Q9R1:6.1", "ICH-Q10:2.7"],
            "probe_terms": [],
            "evidence": "…See Section 2.7 of ICH Q10…",
        },
        {
            "id": "cu001",
            "type": "unanswerable",
            "topic": "u",
            "clauses": ["21CFR11:11.10(d)"],
            "probe_terms": [r"time-?out"],
            "evidence": "",
        },
    ]
    sheet = build_candidate_sheet(cands, load_corpus())
    assert "**Candidate gold `ICH-Q10:2.7`**" in sheet
    assert "**Reference text:** …See Section 2.7 of ICH Q10…" in sheet
    assert "**Near miss `21CFR11:11.10(d)`**" in sheet
    assert "- `time-?out`: no hits" in sheet
    assert "Reference answer" not in sheet
