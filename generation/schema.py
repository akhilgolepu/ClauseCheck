"""The structured answer the model must return (FR-GEN-1).

Either one or more claims, each citing clause IDs from the passages it was
given, or `insufficient_evidence: true` with no claims. The JSON Schema is
passed to Ollama as the output format, so a model that supports structured
output can't produce anything else; parsing still checks it.
"""

import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class Claim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, description="One statement supported by the cited clauses")
    citations: list[str] = Field(
        description='Clause IDs exactly as given in the passages, e.g. "21CFR11:11.10(e)"'
    )


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    claims: list[Claim] = Field(default_factory=list)
    insufficient_evidence: bool = Field(
        default=False, description="True when the passages don't support an answer; no claims then"
    )
    reason: str | None = Field(default=None, description="Why the evidence is insufficient")


class AnswerParseError(ValueError):
    """The model's output isn't an Answer."""


def answer_json_schema() -> dict[str, Any]:
    return Answer.model_json_schema()


def parse_answer(raw: str) -> Answer:
    """Parse model output; tolerates a ```json fence around the object."""
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :] if "{" in text else text
    try:
        return Answer.model_validate(json.loads(text))
    except (json.JSONDecodeError, ValidationError) as exc:
        raise AnswerParseError(str(exc).splitlines()[0]) from exc
