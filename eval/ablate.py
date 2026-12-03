"""Run an ablation grid and write its results table.

    python -m eval.ablate --grid configs/ablations/phase2.yaml [--split dev]

Each variant is the base config with dotted-key overrides, run retrieval-only
through eval.run (so every variant also gets its own run file). The table goes
to eval/runs/ablations/<timestamp>_<grid>.md, listing every variant's run file.
"""

import argparse
import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from core.settings import PROJECT_ROOT, get_settings
from eval.run import run

COLUMNS = [
    ("recall@500tok", "R@500tok"),
    ("recall@1000tok", "R@1000tok"),
    ("recall@2500tok", "R@2500tok"),
    ("recall@5", "R@5"),
    ("recall@10", "R@10"),
    ("mrr", "MRR"),
]


def apply_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Deep-copy base and set each override; dotted keys reach into nested dicts.

    A dict value replaces the whole sub-dict (so `chunking: {strategy: fixed}`
    drops clause-only keys such as headers); dotted keys change one field.
    """
    config = copy.deepcopy(base)
    for key, value in overrides.items():
        *parents, leaf = key.split(".")
        node = config
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = copy.deepcopy(value)
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description="Run an ablation grid.")
    parser.add_argument("--grid", required=True, type=Path)
    parser.add_argument("--split", default="dev", choices=["dev"])  # never the test set
    args = parser.parse_args()

    grid = yaml.safe_load(args.grid.read_text())
    base = yaml.safe_load((PROJECT_ROOT / grid["base"]).read_text())
    rows = []
    for variant in grid["variants"]:
        config = apply_overrides(base, variant["set"])
        config["name"] = variant["name"]
        print(f"== {variant['name']}", flush=True)
        path = run(config, args.split, None, generate=False, verbose=False)
        record = json.loads(path.read_text())
        rows.append((variant["name"], record, path))

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    out = get_settings().eval_runs_dir / "ablations" / f"{stamp}_{args.grid.stem}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    first = rows[0][1]
    lines = [
        f"# Ablation: {args.grid.stem} ({args.split})",
        "",
        f"Commit {str(first['git_commit'])[:7]}"
        f"{' (dirty tree)' if first['git_dirty'] else ''}, corpus {first['corpus_version']}, "
        f"{first['metrics']['n_answerable']} answerable items.",
        "",
        "| Variant | Chunks | " + " | ".join(c[1] for c in COLUMNS) + " | Retrieval p50 / p95 |",
        "| --- | --- | " + " | ".join("---" for _ in COLUMNS) + " | --- |",
    ]
    for name, record, _ in rows:
        r = record["metrics"]["retrieval"]
        lat = record["ops"]["latency_ms"]["retrieval"]
        cells = " | ".join(f"{r[key]:.3f}" for key, _ in COLUMNS)
        lines.append(
            f"| {name} | {record['ops']['n_chunks']} | {cells} "
            f"| {lat['p50']:.0f} / {lat['p95']:.0f} ms |"
        )
    lines += ["", "Run files:", ""]
    lines += [f"- {name}: `{path.relative_to(PROJECT_ROOT)}`" for name, _, path in rows]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
