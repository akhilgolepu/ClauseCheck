import json
import logging
import time

import pytest

from core.telemetry import QueryTrace, llm_cost, log_trace


def test_stages_are_timed_and_repeated_stages_accumulate() -> None:
    trace = QueryTrace()
    with trace.stage("retrieval"):
        time.sleep(0.01)
    with trace.stage("generation"):
        pass
    with trace.stage("generation"):  # a retry
        time.sleep(0.01)
    assert trace.stages_ms["retrieval"] >= 10
    assert trace.stages_ms["generation"] >= 10
    record = trace.to_record()
    assert record["total_ms"] == pytest.approx(sum(record["stages_ms"].values()), abs=0.2)


def test_stage_is_recorded_even_when_it_raises() -> None:
    trace = QueryTrace()
    with pytest.raises(RuntimeError), trace.stage("generation"):
        raise RuntimeError("model down")
    assert "generation" in trace.stages_ms


def test_tokens_and_cost_sum_over_llm_calls() -> None:
    assert llm_cost(1_000_000, 500_000, 0.25, 1.25) == pytest.approx(0.875)
    trace = QueryTrace()
    trace.record_llm("generation", "m", 2000, 100, 1.0, 5.0)
    trace.record_llm("generation", "m", 2100, 80, 1.0, 5.0)  # retry
    trace.record_llm("judge", "local", 900, 20)  # local model: no cost
    assert (trace.tokens_in, trace.tokens_out) == (5000, 200)
    assert trace.cost_usd == pytest.approx((4100 * 1.0 + 180 * 5.0) / 1e6)


def test_log_line_is_json_and_omits_the_query_unless_given(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace = QueryTrace(outcome={"abstained": True, "reason": "low_retrieval_score"})
    with caplog.at_level(logging.INFO, logger="clausecheck.trace"):
        log_trace(trace)
        log_trace(trace, query="What does Part 11 require?")
    first, second = (json.loads(r.getMessage()) for r in caplog.records)
    assert "query" not in first and first["outcome"]["reason"] == "low_retrieval_score"
    assert second["query"] == "What does Part 11 require?"
