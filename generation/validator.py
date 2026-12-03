"""Citation validator (FR-GEN-2): a pure function over an answer and the retrieved set.

Rules:
- every claim cites at least one clause;
- every cited clause ID is in the retrieved set (the clause IDs of the
  passages the model was shown), so nothing is cited that wasn't retrieved;
- an abstention (insufficient_evidence) makes no claims;
- an answer that neither claims nor abstains is invalid.
"""

from dataclasses import dataclass, field

from generation.schema import Answer
from retrieval.base import Hit


@dataclass
class Validation:
    ok: bool
    problems: list[str] = field(default_factory=list)
    out_of_set: list[str] = field(default_factory=list)  # cited IDs not retrieved
    uncited_claims: list[int] = field(default_factory=list)  # claim indexes


def allowed_citations(hits: list[Hit]) -> set[str]:
    """Clause IDs a model may cite: every clause the passages it saw cover."""
    return {cid for hit in hits for cid in hit.chunk.clause_ids}


def validate_citations(answer: Answer, allowed: set[str]) -> Validation:
    problems: list[str] = []
    if answer.insufficient_evidence:
        if answer.claims:
            problems.append("abstained but also made claims")
        return Validation(not problems, problems)
    if not answer.claims:
        return Validation(False, ["no claims and no abstention"])

    uncited = [i for i, claim in enumerate(answer.claims) if not claim.citations]
    out_of_set = list(
        dict.fromkeys(c for claim in answer.claims for c in claim.citations if c not in allowed)
    )
    if uncited:
        problems.append(f"claims without a citation: {', '.join(str(i + 1) for i in uncited)}")
    if out_of_set:
        problems.append(f"cited clauses that were not retrieved: {', '.join(out_of_set)}")
    return Validation(not problems, problems, out_of_set, uncited)
