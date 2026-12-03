"""Test-set groundwork: coverage map, cross-reference inventory, near-miss candidates.

    python -m eval.candidates

Writes to data/private/candidates/ (gitignored; it quotes corpus text):

- coverage.md: which clauses dev uses as gold, and which it never uses
- xrefs.md: every cross-reference in the parsed corpus with the source text that
  makes it, ICH-to-ICH and Part 11 first, marked when dev already uses it
- test_candidates.jsonl: candidate topics and clause IDs only (unused
  clause-level cross-references, and in-corpus near misses for unanswerables)

Nothing here is gold. Questions and reference answers are written and verified
by a person; `python -m eval.review_sheet --candidates` renders the candidates
against the source for that.
"""

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from core.settings import PROJECT_ROOT
from eval.dataset import EvalItem, load_items
from ingest.chunking import clause_keys
from ingest.crossrefs import DOC_MENTIONS
from ingest.parse import load_corpus
from ingest.schema import Clause

OUT_DIR = PROJECT_ROOT / "data" / "private" / "candidates"
DEV_PATH = PROJECT_ROOT / "data" / "eval" / "dev.jsonl"
ICH = {"ICH-Q9R1", "ICH-Q10"}


@dataclass
class Candidate:
    id: str
    type: str  # cross_ref | unanswerable
    topic: str
    clauses: list[str]  # candidate gold (cross_ref) or nearest clauses (unanswerable)
    probe_terms: list[str] = field(default_factory=list)
    origin: str = ""
    evidence: str = ""  # cross_ref: the source text that makes the link


# In-corpus near misses: a specific fact (number, interval, threshold, definition,
# named method) the question asks for, next to a clause that doesn't give it.
# None is a "document not indexed" question; none repeats a dev unanswerable topic.
NEAR_MISSES: list[tuple[str, list[str], list[str]]] = [
    ("Part 11: automatic log-off or session timeout after inactivity",
     ["21CFR11:11.10(d)", "21CFR11:11.300(d)"],
     [r"time-?out", r"log ?off|log ?out", r"inactiv", r"\bidle\b", r"session"]),
    ("Part 11: required encryption algorithm or key length for open systems",
     ["21CFR11:11.30"], [r"encrypt", r"algorithm", r"\bAES\b|\bRSA\b", r"key length", r"cipher"]),
    ("Part 11: which biometric methods are acceptable (fingerprint, iris, voice)",
     ["21CFR11:11.3(b)(3)", "21CFR11:11.200(b)"],
     [r"biometric", r"fingerprint", r"retina|iris", r"voice", r"\bfac(e|ial)\b"]),
    ("Part 11: required time zone for audit-trail time stamps",
     ["21CFR11:11.10(e)"], [r"time ?zone", r"\bUTC\b|\bGMT\b", r"local time", r"clock"]),
    ("Part 11: minimum retention period, in years, for electronic records",
     ["21CFR11:11.10(c)", "21CFR11:11.10(e)"], [r"retention", r"\byears?\b", r"archiv"]),
    ("Part 11: how often audit trails must be reviewed (Annex 11 section 9 says "
     "'regularly reviewed'; Part 11 sets no review duty)",
     ["21CFR11:11.10(e)", "EUGMP-A11:9"], [r"review", r"frequen", r"regularly", r"periodic"]),
    ("Annex 11: required test coverage (percentage or number of test cases) for validation",
     ["EUGMP-A11:4.7"], [r"percent|%", r"coverage", r"test cases?", r"number of"]),
    ("Annex 11: maximum recovery time after a system breakdown",
     ["EUGMP-A11:16"], [r"\bhours?\b", r"recovery time|\bRTO\b", r"restor", r"within"]),
    ("Annex 11: how many people must approve a configuration change",
     ["EUGMP-A11:10"], [r"approv", r"second (person|operator)", r"\btwo\b", r"signator"]),
    ("Annex 11: how often suppliers must be audited",
     ["EUGMP-A11:3.2"], [r"annual|yearly", r"\bevery\b", r"frequen", r"\baudit"]),
    ("Annex 11: required file format for printouts (e.g. PDF/A)",
     ["EUGMP-A11:8.1", "EUGMP-A11:8.2"], [r"\bPDF\b", r"format", r"paper", r"print"]),
    ("Annex 11: how long incident records must be kept",
     ["EUGMP-A11:13"], [r"retain|retention", r"\byears?\b", r"\brecord"]),
    ("Q9(R1): a mandated risk scoring scale (e.g. 1-5 or 1-10)",
     ["ICH-Q9R1:5.3", "ICH-Q9R1:I.2", "ICH-Q9R1:I.3"],
     [r"\bscales?\b", r"1 ?(-|to) ?(5|10)", r"\bscor", r"matrix"]),
    ("Q9(R1): minimum size or required disciplines of a risk management team",
     ["ICH-Q9R1:4.1"], [r"\bteams?\b", r"minimum", r"at least", r"member"]),
    ("Q9(R1): required frequency of risk review (e.g. annual)",
     ["ICH-Q9R1:4.6"], [r"annual", r"frequen", r"interval", r"\bmonths?\b"]),
    ("Q9(R1): definition of risk tolerance or risk appetite",
     ["ICH-Q9R1:7:Risk Acceptance", "ICH-Q9R1:7:Risk"], [r"toleran", r"appetite", r"tolerable"]),
    ("Q9(R1): quantitative threshold that makes a decision 'high importance'",
     ["ICH-Q9R1:5.1", "ICH-Q9R1:5.2"], [r"threshold", r"percent|%", r"quantitativ", r"probabilit"]),
    ("Q9(R1): required template or format for a risk assessment report",
     ["ICH-Q9R1:4.5", "ICH-Q9R1:5.1"], [r"template", r"\bform\b|format", r"\breport"]),
    ("Q10: required frequency of management review (e.g. annual)",
     ["ICH-Q10:2.6", "ICH-Q10:4.1"], [r"annual", r"frequen", r"\bmonths?\b|quarter", r"periodic"]),
    ("Q10: minimum number of performance indicators",
     ["ICH-Q10:4.1", "ICH-Q10:5:Performance Indicators"],
     [r"\bKPIs?\b", r"indicator", r"number of", r"at least"]),
    ("Q10: who must sign or approve the Quality Manual",
     ["ICH-Q10:1.8"], [r"approv", r"\bsign", r"author"]),
    ("Q10: definition of data integrity",
     ["ICH-Q10:5:Quality", "ICH-Q10:5:Knowledge Management"],
     [r"data integrity", r"integrity", r"\bALCOA"]),
    ("Q10: retention period for documentation after product discontinuation",
     ["ICH-Q10:3.1.4"], [r"retention|retain", r"\byears?\b", r"period"]),
    ("Q10: required contents of a technology transfer protocol",
     ["ICH-Q10:3.1.2"], [r"protocol", r"template", r"\breport", r"content"]),
]  # fmt: skip


def _evidence(clause: Clause, ref: str, doc_ids: set[str]) -> str | None:
    """The text in the source clause that makes the reference, or None."""
    if ref in doc_ids:
        pattern = DOC_MENTIONS[ref].pattern
    elif ref.split(":")[0] in doc_ids:  # another document's section, either word order
        sec = re.escape(ref.split(":", 1)[1])
        pattern = rf"Q\d+(?:\s*\(R1\))?,?\s+[Ss]ection\s+{sec}|[Ss]ection\s+{sec}\s+of\s+ICH"
    elif (
        clause.doc_id == "21CFR11"
        and "(" in ref
        and ref.split("(")[0] == clause.clause_id.split("(")[0]
    ):
        pattern = r"paragraphs?\s+[^.]*?\(" + re.escape(ref.split("(")[1].rstrip(")")) + r"\)"
    elif clause.doc_id == "21CFR11":
        pattern = r"§*\s*" + re.escape(ref) + r"\b"
    elif ref.startswith("Annex"):
        pattern = re.escape(ref) + r"\b"
    elif re.fullmatch(r"[IVX]+\.\d+", ref):  # "Annex II.2"
        pattern = r"Annex\s+" + re.escape(ref) + r"\b"
    else:
        pattern = r"[Ss]ections?\s+" + re.escape(ref) + r"\b"
    m = re.search(pattern, clause.text)
    if not m:
        return None
    return "…" + clause.text[max(0, m.start() - 70) : m.end() + 40].replace("\n", " ") + "…"


def _resolve(target: str, keys: set[str]) -> list[str]:
    if target in keys:
        return [target]
    return sorted(k for k in keys if k.startswith((target + ".", target + "(", target + ":")))


@dataclass
class Link:
    source: str
    target: str  # clause key, section key or document ID
    level: str  # clause | section | document
    resolved: list[str]
    evidence: str | None
    used_by: list[str]

    @property
    def group(self) -> int:
        src_doc = self.source.split(":")[0]
        tgt_doc = self.target.split(":")[0]
        if src_doc in ICH and tgt_doc in ICH and src_doc != tgt_doc:
            return 0  # ICH-to-ICH
        if src_doc == "21CFR11":
            return 1
        return 2


def cross_ref_links(clauses: list[Clause], dev: list[EvalItem]) -> list[Link]:
    keys = clause_keys(clauses)
    doc_ids = {c.doc_id for c in clauses}
    links = []
    for clause in clauses:
        for ref in clause.cross_refs:
            if ref in doc_ids:
                target, level, resolved = ref, "document", []
            else:
                target = ref if ref.split(":")[0] in doc_ids else f"{clause.doc_id}:{ref}"
                resolved = _resolve(target, keys)
                level = "clause" if resolved == [target] else "section"
            used = [
                item.id
                for item in dev
                if any(g == clause.key or g.startswith(clause.key + "(") for g in item.gold_clauses)
                and any(g in resolved or g == target for g in item.gold_clauses if g != clause.key)
            ]
            links.append(
                Link(clause.key, target, level, resolved, _evidence(clause, ref, doc_ids), used)
            )
    return sorted(links, key=lambda link: (link.group, link.level == "document", link.source))


def coverage_md(clauses: list[Clause], dev: list[EvalItem]) -> str:
    used: dict[str, list[str]] = {}
    for item in dev:
        for g in item.gold_clauses:
            used.setdefault(g, []).append(item.id)
    lines = ["# Dev gold coverage", "", "Keys used as gold include eCFR sub-paragraphs.", ""]
    by_doc: dict[str, list[Clause]] = {}
    for clause in clauses:
        by_doc.setdefault(clause.doc_id, []).append(clause)
    for doc_id, doc_clauses in by_doc.items():
        hit = [c for c in doc_clauses if any(k == c.key or k.startswith(c.key + "(") for k in used)]
        lines += [f"## {doc_id}: {len(hit)} of {len(doc_clauses)} clauses used by dev", ""]
        lines += ["| Clause | Title | Dev items |", "| --- | --- | --- |"]
        for c in doc_clauses:
            ids = sorted(
                {i for k, v in used.items() if k == c.key or k.startswith(c.key + "(") for i in v}
            )
            lines.append(f"| `{c.key}` | {c.title or ''} | {', '.join(ids) or '**never used**'} |")
        lines.append("")
    return "\n".join(lines)


def xrefs_md(links: list[Link]) -> str:
    names = {0: "ICH-to-ICH", 1: "Part 11", 2: "Within one ICH or EU document"}
    lines = [
        "# Cross-reference inventory",
        "",
        "Every reference the parser found, with the source text that makes it. A link with no",
        "quoted evidence is a parser artifact: drop it. Document-level links name a whole",
        "document, so they can't be a clause-level gold pair on their own.",
        "",
    ]
    for group in (0, 1, 2):
        rows = [link for link in links if link.group == group]
        lines += [f"## {names[group]} ({len(rows)})", ""]
        lines += ["| Source | Target | Level | Resolves to | Used by dev | Evidence |"]
        lines += ["| --- | --- | --- | --- | --- | --- |"]
        for link in rows:
            resolved = ", ".join(f"`{k}`" for k in link.resolved[:4])
            if len(link.resolved) > 4:
                resolved += f" (+{len(link.resolved) - 4})"
            evidence = link.evidence or "**NO TEXT EVIDENCE**"
            lines.append(
                f"| `{link.source}` | `{link.target}` | {link.level} | {resolved} "
                f"| {', '.join(link.used_by) or 'no'} | {evidence} |"
            )
        lines.append("")
    return "\n".join(lines)


def candidates(links: list[Link], keys: set[str]) -> list[Candidate]:
    out = []
    n = 0
    for link in links:
        if link.level == "document" or link.used_by or not link.evidence:
            continue
        n += 1
        target = link.resolved[0] if link.level == "section" else link.target
        out.append(
            Candidate(
                id=f"cx{n:03d}",
                type="cross_ref",
                topic=f"{link.source} refers to {link.target}",
                clauses=[link.source, target],
                origin="xrefs.md",
                evidence=link.evidence,
            )
        )
    for i, (topic, near, probes) in enumerate(NEAR_MISSES, start=1):
        missing = [k for k in near if k not in keys]
        if missing:
            raise ValueError(f"near-miss {topic!r} names unknown clauses {missing}")
        out.append(Candidate(f"cu{i:03d}", "unanswerable", topic, near, probes, "near-miss"))
    return out


def main() -> None:
    clauses = load_corpus()
    dev = load_items(DEV_PATH)
    links = cross_ref_links(clauses, dev)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "coverage.md").write_text(coverage_md(clauses, dev))
    (OUT_DIR / "xrefs.md").write_text(xrefs_md(links))
    cands = candidates(links, clause_keys(clauses))
    path: Path = OUT_DIR / "test_candidates.jsonl"
    with path.open("w") as f:
        for cand in cands:
            f.write(json.dumps(asdict(cand), ensure_ascii=False) + "\n")
    kinds = {t: sum(c.type == t for c in cands) for t in ("cross_ref", "unanswerable")}
    print(f"wrote {OUT_DIR.relative_to(PROJECT_ROOT)}/: coverage.md, xrefs.md, "
          f"test_candidates.jsonl ({kinds})")  # fmt: skip


if __name__ == "__main__":
    main()
