import json

import pytest

from generation.grounded import (
    ABSTAIN_INSUFFICIENT,
    ABSTAIN_INVALID,
    ABSTAIN_LOW_SCORE,
    answer_with_validation,
    grounded_answer,
)
from generation.schema import Answer, AnswerParseError, answer_json_schema, parse_answer
from generation.validator import allowed_citations, validate_citations
from ingest.chunking import Chunk
from retrieval.base import Hit

ALLOWED = {"21CFR11:11.10(e)", "EUGMP-A11:9"}


def _answer(*claims: tuple[str, list[str]], insufficient: bool = False) -> str:
    return json.dumps(
        {
            "claims": [{"text": t, "citations": c} for t, c in claims],
            "insufficient_evidence": insufficient,
        }
    )


GOOD = _answer(("Audit trails are time-stamped.", ["21CFR11:11.10(e)"]))
OUT_OF_SET = _answer(("Audit trails are time-stamped.", ["21CFR11:11.10(c)"]))
UNCITED = _answer(("Audit trails are time-stamped.", []))


# -- schema -------------------------------------------------------------------


def test_parse_answer_accepts_fenced_json_and_rejects_bad_shapes() -> None:
    assert parse_answer(f"```json\n{GOOD}\n```").claims[0].citations == ["21CFR11:11.10(e)"]
    for bad in ["not json", '{"claims": [{"text": "x"}]}', '{"claims": [], "extra": 1}']:
        with pytest.raises(AnswerParseError):
            parse_answer(bad)


def test_json_schema_names_the_answer_fields() -> None:
    schema = answer_json_schema()
    assert set(schema["properties"]) == {"claims", "insufficient_evidence", "reason"}


# -- validator ------------------------------------------------------------------


def test_valid_answer_passes() -> None:
    assert validate_citations(parse_answer(GOOD), ALLOWED).ok


def test_citation_outside_the_retrieved_set_is_rejected() -> None:
    v = validate_citations(parse_answer(OUT_OF_SET), ALLOWED)
    assert not v.ok and v.out_of_set == ["21CFR11:11.10(c)"]


def test_uncited_claim_is_rejected() -> None:
    v = validate_citations(parse_answer(UNCITED), ALLOWED)
    assert not v.ok and v.uncited_claims == [0]


def test_abstention_must_not_make_claims_and_empty_answer_is_invalid() -> None:
    assert validate_citations(Answer(insufficient_evidence=True), ALLOWED).ok
    both = parse_answer(_answer(("x", ["EUGMP-A11:9"]), insufficient=True))
    assert not validate_citations(both, ALLOWED).ok
    assert not validate_citations(Answer(), ALLOWED).ok


def test_allowed_citations_are_the_clauses_the_passages_cover() -> None:
    chunk = Chunk("c", "D", "t", 0, 1, ["21CFR11:11.3(b)", "21CFR11:11.3(b)(4)"])
    assert allowed_citations([Hit(chunk, 0.9)]) == {"21CFR11:11.3(b)", "21CFR11:11.3(b)(4)"}


# -- retry-once-then-abstain flow ----------------------------------------------


def _generator(*outputs: str) -> tuple:
    seen: list[str | None] = []
    queue = list(outputs)

    def generate(feedback: str | None) -> str:
        seen.append(feedback)
        return queue.pop(0)

    return generate, seen


def test_valid_first_attempt_is_returned_without_retry() -> None:
    generate, seen = _generator(GOOD)
    outcome = answer_with_validation(generate, ALLOWED)
    assert not outcome.abstained and outcome.answer is not None
    assert seen == [None]


def test_invalid_then_valid_retries_once_with_feedback() -> None:
    generate, seen = _generator(OUT_OF_SET, GOOD)
    outcome = answer_with_validation(generate, ALLOWED)
    assert not outcome.abstained
    assert seen[0] is None and "21CFR11:11.10(c)" in str(seen[1])
    assert "EUGMP-A11:9" in str(seen[1])  # feedback lists the citable IDs
    assert [bool(a.problems) for a in outcome.attempts] == [True, False]


@pytest.mark.parametrize("first,second", [(OUT_OF_SET, UNCITED), ("not json", "still not json")])
def test_two_failures_abstain(first: str, second: str) -> None:
    generate, seen = _generator(first, second)
    outcome = answer_with_validation(generate, ALLOWED)
    assert outcome.abstained and outcome.abstain_reason == ABSTAIN_INVALID
    assert outcome.answer is None and len(seen) == 2


def test_model_abstention_is_reported_as_insufficient_evidence() -> None:
    generate, _ = _generator(_answer(insufficient=True))
    outcome = answer_with_validation(generate, ALLOWED)
    assert outcome.abstained and outcome.abstain_reason == ABSTAIN_INSUFFICIENT


def test_low_retrieval_score_abstains_without_calling_the_model() -> None:
    generate, seen = _generator(GOOD)
    hits = [Hit(Chunk("c", "D", "t", 0, 1, ["EUGMP-A11:9"]), 0.2)]
    outcome = grounded_answer(generate, hits, ALLOWED, threshold=0.5)
    assert outcome.abstain_reason == ABSTAIN_LOW_SCORE and seen == []
    assert not grounded_answer(generate, hits, ALLOWED, threshold=0.1).abstained
    assert grounded_answer(generate, [], ALLOWED, threshold=0.1).abstained
