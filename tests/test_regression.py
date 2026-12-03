import copy

import pytest

from eval.regression import compare, config_hash, make_reference

RUN = {
    "config": {"name": "a", "split": "dev", "limit": 20, "retrieval": {"method": "hybrid"}},
    "corpus_version": "cv1",
    "git_commit": "abc",
    "metrics": {
        "n_items": 20,
        "retrieval": {"recall@1000tok": 0.80, "recall@5": 0.85, "mrr": 0.75, "recall@1": 0.5},
    },
}
REF = make_reference(RUN, "run-a.json")


def _with(**metrics: float) -> dict:
    run = copy.deepcopy(RUN)
    run["metrics"]["retrieval"] |= metrics
    return run


def test_reference_keeps_the_gated_metrics_and_provenance() -> None:
    assert REF["metrics"] == {"recall@1000tok": 0.80, "recall@5": 0.85, "mrr": 0.75}
    assert (REF["split"], REF["limit"], REF["corpus_version"]) == ("dev", 20, "cv1")


def test_the_config_name_alone_does_not_change_the_hash() -> None:
    renamed = copy.deepcopy(RUN["config"]) | {"name": "b"}
    assert config_hash(renamed) == config_hash(RUN["config"])


@pytest.mark.parametrize(
    "metrics,passed",
    [
        ({}, True),
        ({"recall@1000tok": 0.76}, True),  # within tolerance
        ({"recall@1000tok": 0.75}, True),  # exactly at tolerance
        ({"recall@1000tok": 0.74}, False),
        ({"mrr": 0.60}, False),
        ({"recall@5": 0.99}, True),  # improvements never fail
    ],
)
def test_regressions_beyond_tolerance_fail(metrics: dict, passed: bool) -> None:
    ok, lines = compare(_with(**metrics), REF, tolerance=0.05)
    assert ok is passed
    assert any("REGRESSION" in line for line in lines) is (not passed)


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r["config"].__setitem__("retrieval", {"method": "bm25"}),
        lambda r: r["config"].__setitem__("limit", 10),
        lambda r: r.__setitem__("corpus_version", "cv2"),
    ],
)
def test_incomparable_runs_fail_with_an_explanation(change) -> None:  # type: ignore[no-untyped-def]
    run = copy.deepcopy(RUN)
    change(run)
    ok, lines = compare(run, REF, 0.05)
    assert not ok and "Not comparable" in lines[0]
