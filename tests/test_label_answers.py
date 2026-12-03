import json
from pathlib import Path

import pytest

from eval.label_answers import label_loop, load_labels, make_record, select_items

DETAILS = [{"id": f"d{i:03d}", "type": "lookup", "answer": f"answer {i}"} for i in range(10)]
DETAILS.append({"id": "d999", "type": "lookup"})  # retrieval-only item: no answer


def test_sample_is_seeded_stable_and_skips_unanswered_and_done() -> None:
    first = select_items(DETAILS, 5, seed=0, done=set())
    assert [d["id"] for d in first] == [d["id"] for d in select_items(DETAILS, 5, 0, set())]
    assert all("answer" in d for d in first)
    rest = select_items(DETAILS, 5, seed=0, done={first[0]["id"]})
    assert [d["id"] for d in rest] == [d["id"] for d in first[1:]]
    assert len(select_items(DETAILS, 50, 0, set())) == 10


def test_records_require_a_claim_for_non_faithful_labels() -> None:
    record = make_record("run1", DETAILS[0], "unfaithful", "Part 11 requires blockchain", "")
    assert record["offending_claim"] == "Part 11 requires blockchain"
    assert record["notes"] is None and len(record["answer_sha256"]) == 16
    assert make_record("run1", DETAILS[0], "faithful", "", "")["offending_claim"] is None
    with pytest.raises(ValueError, match="offending claim"):
        make_record("run1", DETAILS[0], "partial", " ", "")
    with pytest.raises(ValueError, match="unknown label"):
        make_record("run1", DETAILS[0], "great", "", "")


def test_loop_records_labels_skips_reprompts_and_quits(tmp_path: Path) -> None:
    answers = iter(
        [
            "x",  # invalid key: asked again
            "f",
            "",  # notes
            "s",  # skip
            "u",
            "",  # empty claim: asked again
            "It cites 11.10(c)",
            "wrong clause",
            "q",
        ]
    )
    shown: list[str] = []
    path = tmp_path / "labels.jsonl"
    written = label_loop(
        "run1", DETAILS[:4], lambda d: d["answer"], lambda _: next(answers), shown.append, path
    )
    assert written == 2
    records = load_labels(path)
    assert [(r["item_id"], r["label"]) for r in records] == [
        ("d000", "faithful"),
        ("d002", "unfaithful"),
    ]
    assert records[1]["offending_claim"] == "It cites 11.10(c)"
    assert records[1]["notes"] == "wrong clause"
    assert all(json.dumps(r) for r in records)
    assert len(shown) == 4  # d003 was shown, then quit
