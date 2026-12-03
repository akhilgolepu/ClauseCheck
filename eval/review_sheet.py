"""Write a human review sheet for an eval split: each question beside its gold clause text.

    python -m eval.review_sheet --split dev

The sheet points at the source location (eCFR section link, or PDF page) so each
gold label can be checked against the original, not just against the parser.
It contains corpus text, so it goes to data/private/ (gitignored). Marking an
item verified stays a manual edit of data/eval/<split>.jsonl.
"""

import argparse
import json
import re
from pathlib import Path

from core.settings import PROJECT_ROOT, get_settings
from eval.dataset import EvalItem, load_items
from ingest.chunking import render_document
from ingest.fetch import load_manifest
from ingest.parse import load_corpus
from ingest.schema import Clause

OUT_DIR = PROJECT_ROOT / "data" / "private" / "review"

CHECKLIST = """\
For each item, against the source (not this sheet's text):
1. The gold clause(s) contain the answer; for multi-clause and cross-reference
   items, every gold clause is needed.
2. No other clause is needed, and no better clause exists.
3. The reference answer says only what the gold text supports.
4. Unanswerable: nothing in the corpus answers the specific question (the near
   miss is only adjacent).

Then set `"verified": true` for that item in data/eval/{split}.jsonl.
"""


def _source_pointer(clause: Clause, doc: dict) -> str:
    if doc["format"] == "xml":
        section = re.match(r"[\d.]+", clause.clause_id)
        section_id = section.group(0) if section else clause.clause_id
        url = f"https://www.ecfr.gov/on/{doc['version']}/title-21/section-{section_id}"
        return f"[eCFR § {section_id} as of {doc['version']}]({url})"
    return f"{doc['title']}, PDF page {clause.page} ([source]({doc['source_url']}))"


def clause_index(clauses: list[Clause]) -> tuple[dict[str, str], dict[str, Clause]]:
    """Rendered text for every key (clauses and eCFR sub-paragraphs) and its owning clause."""
    texts: dict[str, str] = {}
    owner: dict[str, Clause] = {}
    by_doc: dict[str, list[Clause]] = {}
    for clause in clauses:
        by_doc.setdefault(clause.doc_id, []).append(clause)
    for doc_clauses in by_doc.values():
        text, spans = render_document(doc_clauses)
        for key, (start, end) in spans.items():
            texts[key] = text[start:end]
        for clause in doc_clauses:
            for key in spans:
                if key == clause.key or key.startswith(clause.key + "("):
                    owner[key] = clause
    return texts, owner


def manifest_docs() -> dict[str, dict]:
    return {d["doc_id"]: d for d in load_manifest(get_settings().corpus_manifest_path)["documents"]}


def clause_block(
    key: str, texts: dict[str, str], owner: dict[str, Clause], docs: dict, label: str = ""
) -> list[str]:
    """A key's source pointer and quoted text, as sheet lines."""
    clause = owner[key]
    quoted = "\n".join(f"> {ln}" for ln in texts[key].splitlines())
    head = f"{label} `{key}`" if label else f"`{key}`"
    return [f"**{head}**: {_source_pointer(clause, docs[clause.doc_id])}", "", quoted, ""]


def grep_block(terms: list[str], clauses: list[Clause]) -> list[str]:
    """Every corpus hit per probe term, as sheet lines."""
    lines = ["**Corpus grep** (confirm no hit answers the question):", ""]
    for term in terms:
        hits = _grep(term, clauses)
        lines.append(f"- `{term}`: {len(hits)} hit(s)" if hits else f"- `{term}`: no hits")
        lines += [f"  - {hit}" for hit in hits[:MAX_HITS]]
        if len(hits) > MAX_HITS:
            lines.append(f"  - … {len(hits) - MAX_HITS} more")
    return [*lines, ""]


def build_sheet(items: list[EvalItem], clauses: list[Clause], split: str) -> str:
    docs = manifest_docs()
    texts, owner = clause_index(clauses)

    verified = sum(i.verified for i in items)
    lines = [
        f"# Review sheet: {split} ({len(items)} items, {verified} verified)",
        "",
        CHECKLIST.format(split=split),
    ]
    for item in items:
        mark = "x" if item.verified else " "
        lines += [
            f"## [{mark}] {item.id} · {item.type}",
            "",
            f"**Question:** {item.question}",
            "",
            f"**Reference answer:** {item.reference_answer}",
            "",
        ]
        if item.notes:
            lines += [f"**Notes:** {item.notes}", ""]
        for key in item.gold_clauses:
            lines += clause_block(key, texts, owner, docs, label="Gold")
        if not item.answerable:
            lines += grep_block(item.probe_terms, clauses)
    return "\n".join(lines)


MAX_HITS = 15


def _grep(pattern: str, clauses: list[Clause]) -> list[str]:
    hits = []
    for clause in clauses:
        for m in re.finditer(pattern, clause.text, re.IGNORECASE):
            context = clause.text[max(0, m.start() - 60) : m.end() + 60].replace("\n", " ")
            hits.append(f"`{clause.key}`: …{context}…")
    return hits


CANDIDATE_CHECKLIST = """\
Candidates are topics and clause IDs only; nothing here is gold.
For each one you keep, against the source (not this sheet's text):
1. Cross-reference: the source clause really makes the quoted reference, and the
   target clause is what it points to. Write the question so it needs both.
2. Unanswerable: no grep hit answers the specific question; the listed clauses
   are only adjacent.
Then write the question and reference answer yourself.
"""


def build_candidate_sheet(cands: list[dict], clauses: list[Clause]) -> str:
    docs = manifest_docs()
    texts, owner = clause_index(clauses)
    lines = [f"# Test-set candidates ({len(cands)})", "", CANDIDATE_CHECKLIST]
    for cand in cands:
        lines += [f"## [ ] {cand['id']} · {cand['type']}", "", f"**Topic:** {cand['topic']}", ""]
        if cand.get("evidence"):
            lines += [f"**Reference text:** {cand['evidence']}", ""]
        label = "Candidate gold" if cand["type"] != "unanswerable" else "Near miss"
        for key in cand["clauses"]:
            lines += clause_block(key, texts, owner, docs, label=label)
        if cand["type"] == "unanswerable":
            lines += grep_block(cand["probe_terms"], clauses)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a review sheet for an eval split.")
    parser.add_argument("--split", default="dev", choices=["dev", "test"])
    parser.add_argument(
        "--candidates", action="store_true", help="review data/private/candidates/ instead"
    )
    args = parser.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.candidates:
        source = PROJECT_ROOT / "data" / "private" / "candidates" / "test_candidates.jsonl"
        cands = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
        out = OUT_DIR / "test_candidates_review.md"
        out.write_text(build_candidate_sheet(cands, load_corpus()))
        print(f"wrote {out.relative_to(PROJECT_ROOT)}")
        return
    split = args.split
    items = load_items(PROJECT_ROOT / "data" / "eval" / f"{split}.jsonl")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path: Path = OUT_DIR / f"{split}_review.md"
    path.write_text(build_sheet(items, load_corpus(), split))
    print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
