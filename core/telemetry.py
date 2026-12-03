"""Per-query trace: latency per stage, LLM tokens and cost, logged as one JSON line.

FR-OPS-3 asks for structured logs of latency, tokens and cost per query. A
trace never holds uploaded SOP text (NFR-5); the query itself is included only
when the caller passes it (the public demo logs queries, eval runs keep them in
their run files instead).
"""

import json
import logging
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

LOGGER = logging.getLogger("clausecheck.trace")


def llm_cost(
    tokens_in: int, tokens_out: int, usd_per_mtok_in: float, usd_per_mtok_out: float
) -> float:
    return (tokens_in * usd_per_mtok_in + tokens_out * usd_per_mtok_out) / 1e6


@dataclass
class LlmCall:
    stage: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float


@dataclass
class QueryTrace:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    stages_ms: dict[str, float] = field(default_factory=dict)
    llm_calls: list[LlmCall] = field(default_factory=list)
    outcome: dict[str, Any] = field(default_factory=dict)  # e.g. abstained, reason

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Time a block; repeated stages (e.g. a retry) accumulate."""
        started = time.perf_counter()
        try:
            yield
        finally:
            elapsed = (time.perf_counter() - started) * 1000
            self.stages_ms[name] = self.stages_ms.get(name, 0.0) + elapsed

    def record_llm(
        self,
        stage: str,
        model: str,
        tokens_in: int,
        tokens_out: int,
        usd_per_mtok_in: float = 0.0,
        usd_per_mtok_out: float = 0.0,
    ) -> None:
        cost = llm_cost(tokens_in, tokens_out, usd_per_mtok_in, usd_per_mtok_out)
        self.llm_calls.append(LlmCall(stage, model, tokens_in, tokens_out, cost))

    @property
    def tokens_in(self) -> int:
        return sum(c.tokens_in for c in self.llm_calls)

    @property
    def tokens_out(self) -> int:
        return sum(c.tokens_out for c in self.llm_calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.llm_calls)

    def to_record(self, query: str | None = None) -> dict[str, Any]:
        record: dict[str, Any] = {
            "trace_id": self.trace_id,
            "stages_ms": {k: round(v, 1) for k, v in self.stages_ms.items()},
            "total_ms": round(sum(self.stages_ms.values()), 1),
            "llm_calls": [vars(c) for c in self.llm_calls],
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost_usd": round(self.cost_usd, 8),
            "outcome": self.outcome,
        }
        if query is not None:
            record["query"] = query
        return record


def log_trace(trace: QueryTrace, query: str | None = None, logger: logging.Logger = LOGGER) -> None:
    logger.info(json.dumps(trace.to_record(query), sort_keys=True))
