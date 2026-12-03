"""Hand-label system answers for judge validation (PRD 6.5).

    python -m eval.label_answers --run eval/runs/<run>.json [--n 40] [--seed 0]
    python -m eval.label_answers --run eval/runs/<run>.json --sheet   # markdown copy

Shows each sampled item's question, the passages the model was given and its
answer, and appends a label to data/eval/judge_labels.jsonl:

    faithful    every claim is supported by the passages shown
    partial     some claims supported, at least one not
    unfaithful  the answer's main claim isn't supported (or it answers from outside them)

Partial and unfaithful labels quote the offending claim. Labelling resumes:
items already labelled for that run are skipped. The passages are rebuilt from
the run's own config, and the tool refuses if the corpus changed since the run.
That check covers the source files, not the parser: if a parser change altered
chunk text since the run, label a fresh run instead.
"""

import argparse
import hashlib
import json
import random
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from core.settings import PROJECT_ROOT, get_settings
from eval.dataset import load_items
from ingest.chunking import Chunk
from ingest.fetch import load_manifest
from ingest.parse import load_corpus
from retrieval.pipeline import build_chunks

LABELS_PATH = PROJECT_ROOT / "data" / "eval" / "judge_labels.jsonl"
SHEET_PATH = PROJECT_ROOT / "data" / "private" / "review" / "judge_sheet.md"
LABELS = {"f": "faithful", "p": "partial", "u": "unfaithful"}


def answer_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def load_labels(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def select_items(
    details: list[dict[str, Any]], n: int, seed: int, done: set[str]
) -> list[dict[str, Any]]:
    """A seeded sample of answered items (stable across resumes), minus those done."""
    answered = [d for d in details if d.get("answer")]
    sample = random.Random(seed).sample(answered, min(n, len(answered)))
    return [d for d in sample if d["id"] not in done]


def passages_for(
    run: dict[str, Any], chunks: dict[str, Chunk], item: dict[str, Any]
) -> list[Chunk]:
    k = run["config"].get("generation", {}).get("context_k", 5)
    return [chunks[cid] for cid in item["retrieved"][:k]]


def render(question: str, passages: list[Chunk], answer: str) -> str:
    lines = [f"QUESTION: {question}", "", "PASSAGES THE MODEL WAS GIVEN:"]
    for i, p in enumerate(passages, 1):
        lines += ["", f"[{i}] {p.chunk_id}" + (f"  ({p.header})" if p.header else ""), p.text]
    lines += ["", "ANSWER:", answer]
    return "\n".join(lines)


def make_record(
    run_id: str, item: dict[str, Any], label: str, claim: str, notes: str
) -> dict[str, Any]:
    if label not in LABELS.values():
        raise ValueError(f"unknown label {label!r}")
    if label != "faithful" and not claim.strip():
        raise ValueError("partial and unfaithful labels need the offending claim")
    return {
        "run": run_id,
        "item_id": item["id"],
        "label": label,
        "offending_claim": claim.strip() or None,
        "notes": notes.strip() or None,
        "answer_sha256": answer_hash(item["answer"]),
        "labeled_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }


def label_loop(
    run_id: str,
    items: list[dict[str, Any]],
    show: Callable[[dict[str, Any]], str],
    ask: Callable[[str], str],
    out: Callable[[str], None],
    labels_path: Path,
) -> int:
    """Label until done or quit; returns how many labels were written."""
    written = 0
    for n, item in enumerate(items, 1):
        out(f"\n{'=' * 78}\n[{n}/{len(items)}] {item['id']} ({item['type']})\n\n{show(item)}\n")
        while True:
            key = (
                ask("Label [f]aithful / [p]artial / [u]nfaithful, [s]kip, [q]uit: ").strip().lower()
            )
            if key in {"f", "p", "u", "s", "q"}:
                break
        if key == "q":
            break
        if key == "s":
            continue
        claim = ""
        while LABELS[key] != "faithful" and not claim.strip():
            claim = ask("Quote the offending claim: ")
        notes = ask("Notes (optional): ")
        record = make_record(run_id, item, LABELS[key], claim, notes)
        labels_path.parent.mkdir(parents=True, exist_ok=True)
        with labels_path.open("a") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        written += 1
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Hand-label answers for judge validation.")
    parser.add_argument("--run", required=True, type=Path, help="a run file with answers")
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--labels", type=Path, default=LABELS_PATH)
    parser.add_argument("--sheet", action="store_true", help="write a markdown copy instead")
    args = parser.parse_args()

    run = json.loads(args.run.read_text())
    run_id = args.run.stem
    manifest = load_manifest(get_settings().corpus_manifest_path)
    if run.get("corpus_version") != manifest.get("corpus_version"):
        raise SystemExit(
            f"Run used corpus {run.get('corpus_version')}, current is "
            f"{manifest.get('corpus_version')}: the passages can't be rebuilt faithfully."
        )
    titles = {d["doc_id"]: d["title"] for d in manifest["documents"]}
    chunks = {c.chunk_id: c for c in build_chunks(load_corpus(), run["config"]["chunking"], titles)}
    split_path = PROJECT_ROOT / "data" / "eval" / f"{run['config']['split']}.jsonl"
    questions = {item.id: item.question for item in load_items(split_path)}
    done = {r["item_id"] for r in load_labels(args.labels) if r["run"] == run_id}
    items = select_items(run["details"], args.n, args.seed, done if not args.sheet else set())
    if not items:
        raise SystemExit("Nothing to label: no answered items left in this run's sample.")

    def show(item: dict[str, Any]) -> str:
        return render(questions[item["id"]], passages_for(run, chunks, item), item["answer"])

    if args.sheet:
        SHEET_PATH.parent.mkdir(parents=True, exist_ok=True)
        body = "\n\n".join(f"## {i['id']} ({i['type']})\n\n```text\n{show(i)}\n```" for i in items)
        SHEET_PATH.write_text(f"# Judge labelling sheet: {run_id}\n\n{body}\n")
        print(f"wrote {SHEET_PATH.relative_to(PROJECT_ROOT)} ({len(items)} items)")
        return
    print(f"{len(done)} already labelled for {run_id}; {len(items)} to go. Labels -> {args.labels}")
    written = label_loop(run_id, items, show, input, print, args.labels)
    print(f"\nwrote {written} label(s) to {args.labels}")


if __name__ == "__main__":
    main()
