"""Compare an eval run with a committed reference; fail on regressions beyond tolerance.

    python -m eval.regression --reference eval/reference/dev_subset.json [--run RUN]
    python -m eval.regression --make-reference --run RUN --reference eval/reference/dev_subset.json

Used by CI's dev-subset eval (FR-OPS-2). A run is compared only when it is
comparable to the reference: same config (by hash), split, item limit and
corpus version. Anything else would compare different experiments. Without
--run, the newest run file is used. Make the reference only after the dev labels
are verified, since its numbers depend on them.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

from core.settings import get_settings

METRICS = ("recall@1000tok", "recall@5", "mrr")
DEFAULT_TOLERANCE = 0.05  # two dev questions' worth at 40 answerable items


def config_hash(config: dict[str, Any]) -> str:
    comparable = {k: v for k, v in config.items() if k != "name"}
    return hashlib.sha256(json.dumps(comparable, sort_keys=True).encode()).hexdigest()[:16]


def make_reference(run: dict[str, Any], source: str) -> dict[str, Any]:
    return {
        "metrics": {m: run["metrics"]["retrieval"][m] for m in METRICS},
        "config_hash": config_hash(run["config"]),
        "split": run["config"]["split"],
        "limit": run["config"].get("limit"),
        "corpus_version": run["corpus_version"],
        "n_items": run["metrics"]["n_items"],
        "source_run": source,
        "git_commit": run["git_commit"],
    }


def compare(
    run: dict[str, Any], reference: dict[str, Any], tolerance: float
) -> tuple[bool, list[str]]:
    """(passed, report lines)."""
    checks = {
        "config_hash": config_hash(run["config"]),
        "split": run["config"]["split"],
        "limit": run["config"].get("limit"),
        "corpus_version": run["corpus_version"],
    }
    mismatched = [k for k, v in checks.items() if reference.get(k) != v]
    if mismatched:
        return False, [
            f"Not comparable with the reference ({', '.join(mismatched)} differ): "
            "regenerate the reference with --make-reference if the change is intended."
        ]
    lines = [
        f"| Metric | Reference | Run | Delta | (tolerance {tolerance}) |",
        "| --- | --- | --- | --- | --- |",
    ]
    passed = True
    for metric in METRICS:
        ref, now = reference["metrics"][metric], run["metrics"]["retrieval"][metric]
        delta = now - ref
        regressed = delta < -tolerance - 1e-9
        passed &= not regressed
        status = "REGRESSION" if regressed else "ok"
        lines.append(f"| {metric} | {ref:.3f} | {now:.3f} | {delta:+.3f} | {status} |")
    return passed, lines


def newest_run(runs_dir: Path) -> Path:
    runs = sorted(runs_dir.glob("*.json"), key=lambda p: p.stat().st_mtime)
    if not runs:
        raise SystemExit(f"No run files in {runs_dir}")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check an eval run against a reference.")
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--run", type=Path, default=None, help="default: newest run file")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--make-reference", action="store_true")
    args = parser.parse_args()

    path = args.run or newest_run(get_settings().eval_runs_dir)
    run = json.loads(path.read_text())
    if args.make_reference:
        args.reference.parent.mkdir(parents=True, exist_ok=True)
        args.reference.write_text(json.dumps(make_reference(run, path.name), indent=2) + "\n")
        print(f"wrote {args.reference} from {path.name}")
        return
    if not args.reference.is_file():
        sys.exit(
            f"No reference at {args.reference}. After the dev labels are verified, create one: "
            f"python -m eval.regression --make-reference --run <run> --reference {args.reference}"
        )
    passed, lines = compare(run, json.loads(args.reference.read_text()), args.tolerance)
    print(f"Run {path.name} vs reference {args.reference}:\n" + "\n".join(lines))
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
