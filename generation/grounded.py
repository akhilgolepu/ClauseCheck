"""Grounded answering flow: score gate, generate, validate, retry once, else abstain.

FR-GEN-3: on validation failure, retry once with the validator's feedback; if
the retry also fails, abstain. FR-GEN-4: abstain before generating when the top
reranker score is below a threshold (tuned on the dev set only, in Phase 3).
The flow takes the generator as a function, so it's testable without a model.
"""

from collections.abc import Callable
from dataclasses import dataclass, field

from generation.schema import Answer, AnswerParseError, parse_answer
from generation.validator import validate_citations
from retrieval.base import Hit

# feedback (None on the first attempt) -> raw model output
Generate = Callable[[str | None], str]

ABSTAIN_LOW_SCORE = "low_retrieval_score"
ABSTAIN_INSUFFICIENT = "insufficient_evidence"
ABSTAIN_INVALID = "citation_validation_failed"


@dataclass
class Attempt:
    raw: str
    problems: list[str]


@dataclass
class Outcome:
    answer: Answer | None  # the validated answer; None when abstaining
    abstained: bool
    abstain_reason: str | None = None
    attempts: list[Attempt] = field(default_factory=list)


def below_threshold(hits: list[Hit], threshold: float | None) -> bool:
    """True when retrieval is too weak to answer from (no hits, or top score too low)."""
    if threshold is None:
        return False
    return not hits or hits[0].score < threshold


def feedback_for(problems: list[str], allowed: set[str]) -> str:
    return (
        "Your previous answer was rejected: "
        + "; ".join(problems)
        + ". Return the JSON again. Every claim must cite at least one of these clause IDs, "
        + f"copied exactly: {', '.join(sorted(allowed))}. If the passages don't support an "
        + 'answer, return {"claims": [], "insufficient_evidence": true}.'
    )


def answer_with_validation(generate: Generate, allowed: set[str], max_retries: int = 1) -> Outcome:
    attempts: list[Attempt] = []
    feedback: str | None = None
    for _ in range(1 + max_retries):
        raw = generate(feedback)
        try:
            answer = parse_answer(raw)
        except AnswerParseError as exc:
            problems = [f"not valid answer JSON ({exc})"]
        else:
            validation = validate_citations(answer, allowed)
            if validation.ok:
                attempts.append(Attempt(raw, []))
                if answer.insufficient_evidence:
                    return Outcome(None, True, ABSTAIN_INSUFFICIENT, attempts)
                return Outcome(answer, False, None, attempts)
            problems = validation.problems
        attempts.append(Attempt(raw, problems))
        feedback = feedback_for(problems, allowed)
    return Outcome(None, True, ABSTAIN_INVALID, attempts)


def grounded_answer(
    generate: Generate, hits: list[Hit], allowed: set[str], threshold: float | None
) -> Outcome:
    """The full flow: gate on retrieval score, then generate with validation."""
    if below_threshold(hits, threshold):
        return Outcome(None, True, ABSTAIN_LOW_SCORE)
    return answer_with_validation(generate, allowed)
