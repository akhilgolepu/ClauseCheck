# ClauseCheck spec (v1, frozen at Phase 0)

ClauseCheck answers questions about regulated quality documents with clause-level citations, abstains when the evidence is weak, and checks SOPs against requirements to produce a gap table. The system and its evaluation are the deliverable.

*Research prototype. Not compliance advice.*

## Corpus cap (frozen)

| Doc ID | Document | Source | Format |
| --- | --- | --- | --- |
| `21CFR11` | 21 CFR Part 11 | eCFR API | XML |
| `EUGMP-A11` | EU GMP Annex 11 | EudraLex Vol. 4 | PDF |
| `ICH-Q9R1` | ICH Q9(R1) | ich.org | PDF |
| `ICH-Q10` | ICH Q10 | ich.org | PDF |

Part 820 (QMSR) is out: its substance is incorporated by reference from ISO 13485, a paid standard. CDSCO documents are future work. Anything else goes under "next steps", not into the corpus.

Plus 10-12 synthetic SOPs with seeded gaps, scored against a private answer key written before the detector.

## User stories

| ID | Persona | Asks | Gets |
| --- | --- | --- | --- |
| US1 | QA analyst | "What does Part 11 require for audit trails?" | Answer with clause citations, or an abstention |
| US2 | Regulatory associate | "Does our change-control SOP cover this guideline?" | Gap table: requirement, SOP section, status, evidence |
| US3 | Auditor | "Which SOPs mention e-signatures, and do they meet the requirement?" | Cross-document results with citations |

## Metric definitions

| Area | Metric | Definition |
| --- | --- | --- |
| Retrieval | recall@k (k = 1, 3, 5, 10) | Fraction of a question's gold clauses covered by the top k passages, averaged over answerable questions |
| Retrieval | recall@B tokens (B = 500, 1000, 2500) | Same, over the top passages that fit in B tokens of retrieved text. **The metric for comparing chunking strategies**: recall@k rewards bigger chunks |
| Retrieval | MRR | Mean of 1 / rank of the first passage covering a gold clause (0 if none in the top 10) |
| Faithfulness | Faithful-answer rate | % of non-abstained answers where every claim is supported by a cited, retrieved passage. LLM judge, validated against ~40 hand labels; Cohen's kappa reported |
| Citation integrity | Out-of-set citation rate | % of citations whose clause ID is not in the retrieved set. Target: 0 |
| Abstention | Correct refusal rate | Abstentions / unanswerable questions |
| Abstention | Wrongful refusal rate | Abstentions / answerable questions |
| Gap detection | Precision, recall, F1 | Per status (met / partial / missing) against the seeded answer key, plus confusion matrix |
| Operations | Latency, cost | p50 / p95 latency (total and per stage); tokens and USD per query |

**Clauses and coverage.** A clause is the smallest numbered unit a citation points to: a first-level paragraph in Part 11 (`11.10(e)`, with its `(1)`/`(i)` sub-paragraphs inside), a numbered section in the PDFs (`4.3`, `I.8`), or one glossary term (`7:Harm`). Gold labels are corpus-wide keys such as `21CFR11:11.10(e)`; a Part 11 numbered sub-paragraph can also be a gold key (`21CFR11:11.3(b)(4)`) and has its own span, so it is scored fairly whether a chunker keeps the parent paragraph whole or splits it. Every chunking strategy chunks the same rendered text, where each clause has a known character span; a passage covers a clause when it holds at least half of the clause, or 300 characters of a long one.

## Phase 1 baseline (dev set, 50 items)

Fixed 500-token chunks, BM25, and a local 8B model answering from the top 5 passages with no citation check. The answer model is Qwen3 8B (Q4_K_M, thinking off) via native Ollama; the earlier rows used Llama 3.1 8B (Q4). Retrieval metrics don't depend on the model.

| Dev set, model | recall@1 | recall@5 | recall@10 | recall@500tok | recall@1000tok | recall@2500tok | MRR | p50 / p95 latency (dev PC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Reviewed, Qwen3 8B (current)** | 0.45 | 0.73 | 0.85 | 0.45 | **0.575** | 0.73 | 0.68 | 2.8 s / 5.3 s |
| Revised, Qwen3 8B | 0.51 | 0.78 | 0.90 | 0.51 | 0.61 | 0.78 | 0.74 | 2.5 s / 5.2 s |
| Revised, Llama 3.1 8B | 0.51 | 0.78 | 0.90 | 0.51 | 0.61 | 0.78 | 0.74 | 5.1 s / 8.3 s |
| First draft, Llama 3.1 8B (superseded) | 0.69 | 0.90 | 0.96 | 0.69 | 0.75 | 0.90 | 0.89 | 3.3 s / 5.0 s |

Runs: current `eval/runs/20261021T120706Z.json` (commit 78a9d04, clean tree); revised with Qwen3 `eval/runs/20261021T111123Z.json` (commit 68b2528); revised with Llama `eval/runs/20261021T101544Z.json` (commit 62b331c); first draft `eval/runs/20261021T093759Z.json`, recorded as commit 80ce17d, which history rewriting renamed to 513829c (identical tree).

The reviewed set fixes reference answers, adds 11.2(a) to d033's gold, rewords d011, d016 and d018, and reads Q10's tables cell by cell. Per item: d011 and d016 fall from 1.0 to 0.0 recall@1000tok once they stop echoing their clause (neither is in the BM25 top 10 any more); d029 rises from 0.5 to 1.0 because Q10 3.2.4 no longer carries scrambled table text; d030's first hit moves from rank 1 to 2 as chunk boundaries shift. No other item changed.

The first draft's questions copied clause wording and named the target section in cross-reference questions, which BM25 matched directly; the revision rewrote those in practitioner language and hid the links, which cost 14 points of recall@1000tok. Recall@k by type on the revised set: lookup 0.72, multi-clause 0.88, cross-reference 0.75. The corpus is still small (46 chunks, so the top 5 is 11% of it).

Unanswerable handling isn't scored until Phase 3, but the answers already show the target failure modes. Llama 3.1 8B answered from "general knowledge" when the passages were silent, and accepted a false premise with a wrong citation (d041, "Which Part 11 clause requires blockchain-based audit trails?", concluded "§ 11.10(c)", quoting text that is actually in 11.10(e)). Qwen3 8B declines 9 of the 10 unanswerables ("the passages do not specify…") but invents a definition on d050 ("ICH Q9(R1) defines residual risk as…"; it doesn't). d041 is the brief's own example, so it is tagged `regression` and is not counted as independent evidence.

Qwen3's 9 of 10 is not a result: the baseline has no abstention mechanism, so it shows either that the unanswerables are easier than intended or that Qwen3 is more cautious. The number that matters comes in Phase 3, wrongful refusals on answerable questions once abstention is on. Both models' runs are kept: identical retrieval with very different answer behaviour is itself a finding for the report.

Latency here is dev-machine latency (RTX 5060, local model) and is not a target. NFR-2 measures latency on the deployment configuration (CPU-only VM plus an LLM API), so latency targets are set when that is measured in Phase 5.

**Unanswerable means** the corpus has no statement that answers the specific question; the correct output is an abstention, optionally naming the nearest clause. All ten are in-corpus near misses (a missing number, threshold, interval or definition next to a real clause), each grep-checked against the parsed text.

**Targets** are margins over the re-run baseline, so they survive the baseline moving. With 40 answerable dev questions, one question moves a recall mean by up to 0.025, so +0.10 is about four questions.

| Metric | Baseline | Target |
| --- | --- | --- |
| recall@1000tok (Phase 2 exit) | 0.575 | baseline + 0.10 (≥ 0.675) |
| MRR | 0.68 | no regression |
| Out-of-set citations | n/a | 0 |
| Wrongful answers on unanswerable | not scored | set after the Phase 3 baseline |
| Wrongful refusals on answerable | n/a | set after the Phase 3 baseline |

Fallback: if recall@1000tok misses 0.675, debug chunking first, before changing retrieval or the reranker.

Targets are pending sign-off; treat the +0.10 margin as a floor, not as evidence. Dev gold labels are pending source verification (`verified: false`); `python -m eval.review_sheet --split dev` writes a review sheet to data/private/review/.

**Correlated items.** Some clauses are gold for several dev items: Q9(R1) 3 for d027, d034 and d035; Q9(R1) 5.1 for d015, d027 and d040; Q10 4.1 for d029 and d039. One retrieval miss can cost several items, so per-item recall is correlated and small differences between configurations need care.

**Tables.** PDF tables (ICH Q10 Tables I–IV and Annex 1) are read cell by cell and rendered as `• Column header: cell text`. Before this, baseline-merging interleaved the columns into scrambled text appended to clauses 3.2.1–3.2.4, which would have polluted embeddings and reranker scores for those clauses.

Known parsing limitation: some ICH Q9(R1) Annex II section titles absorb their first bold sub-heading.

## Phase 2 retrieval ablations (dev set, provisional)

**Provisional:** all 50 dev gold labels were still `verified: false` when this ran. Re-run the grid after verification before treating any row as a result. With 40 answerable items, one question moves a recall mean by up to 0.025, so gaps under ~0.05 are noise.

Full table (17 variants, every run file listed): `eval/runs/ablations/20261203T050134Z_phase2.md`, commit bab2cc4, clean tree. Retrieval only; reranking on the dev PC's RTX 5060.

| Variant | R@500tok | **R@1000tok** | R@2500tok | R@5 | MRR | Retrieval p50 |
| --- | --- | --- | --- | --- | --- | --- |
| fixed500 / bm25 (Phase 1 baseline) | 0.446 | 0.575 | 0.725 | 0.725 | 0.676 | <1 ms |
| fixed500 / hybrid | 0.508 | 0.588 | 0.825 | 0.825 | 0.743 | 8 ms |
| clause / bm25 | 0.512 | 0.688 | 0.863 | 0.625 | 0.638 | <1 ms |
| clause+headers / bm25 | 0.608 | 0.750 | 0.875 | 0.717 | 0.656 | <1 ms |
| clause+headers / hybrid | 0.729 | 0.825 | 0.863 | 0.800 | 0.733 | 7 ms |
| fixed500 / hybrid + rerank | 0.433 | 0.625 | 0.713 | 0.713 | 0.678 | 573 ms |
| clause+headers / hybrid + rerank | 0.767 | 0.879 | 0.950 | 0.867 | 0.841 | 414 ms |
| ... + cross-ref expansion (top 3) | 0.779 | **0.904** | 0.963 | 0.879 | 0.837 | 412 ms |
| ... dense instead of hybrid | 0.767 | 0.892 | 0.975 | 0.867 | 0.843 | 421 ms |
| ... bge-base instead of bge-small | 0.767 | 0.904 | 0.975 | 0.867 | 0.841 | 411 ms |
| ... 256-token clause limit | 0.792 | 0.879 | 0.942 | 0.854 | 0.830 | 313 ms |

What mattered:

1. **Clause boundaries.** Same BM25, structure-aware chunks: recall@1000tok 0.575 → 0.688. Adding "Document > section path" headers → 0.750. Headers help lexical and hybrid retrieval but cost dense-only retrieval at 1000 tokens (0.812 → 0.725): they take tokens and dominate short chunks' embeddings.
2. **Hybrid beats either retriever alone** without a reranker (0.825 at 1000 tokens).
3. **The reranker is the largest single gain**: MRR 0.733 → 0.841, recall@1000tok 0.825 → 0.879. With it, the first stage barely matters (BM25, dense and hybrid are within one question). It *hurts* fixed 500-token chunks (R@5 0.825 → 0.713), because the cross-encoder reads at most 512 word-piece tokens and truncates them.
4. **Cross-reference expansion** (FR-RET-4) fixes the two cross-reference items it targets: d036 (Q9(R1) 5.3 → Q10 1.6.1) and d037 (Q9(R1) 4.6 → 4.4), cross-reference recall@1000tok 0.817 → 0.917, at the cost of one gold clause moving from rank 2 to 3 (d034). Caveat: the cross-document link behind d036 ("ICH Q10, Section 1.6.1") was added to the parser after seeing d036 fail; the rule is general, but it was tuned on dev.
5. **Model size and chunk size don't matter here**: bge-base adds one question (d007); a 256-token limit changes nothing at 1000 tokens and cuts reranking time by a quarter.

**Phase 2 exit check** (target ≥ 0.675 recall@1000tok, a floor): the hybrid + reranker pipeline reaches 0.879, provisionally passed.

**Recommended configuration** (decide after verification): clause chunks (400 tokens, headers), hybrid BM25 + bge-small with RRF, bge-reranker-base, cross-reference expansion over the top 3 hits. Ties are broken toward hybrid, which keeps exact-term matching for queries by clause number (the dev set barely tests these), and toward the smaller embedder.

Still missed at 1000 tokens: d007 and d016 (paraphrased lookups), d019, d029, d031 (11.30 is never retrieved: the question describes open systems without naming them), d033. Pending: the Postgres store and the Postgres full-text vs BM25 comparison (FR-RET-1), blocked while Docker is unavailable.

## Eval hygiene and the test-set freeze rule

1. Eval set: ~150 items. Dev (~50) is for tuning; test (~100, ~20% unanswerable) is frozen at the end of Week 3.
2. On freeze, the test file's SHA-256 is committed. The test runner refuses to run if the hash differs, and logs every execution.
3. The test set is run **once**, on the locked final config, for the headline numbers.
4. Thresholds, prompts, and model choices are tuned on dev only.
5. The SOP answer key is written before the detector; at most one documented tuning iteration against it.
6. The model that generates answers never writes gold labels.
7. Gap-detection numbers are reported as a controlled test on synthetic SOPs, not evidence of real-world performance.

## Cut-line (drop in this order if behind)

1. CDSCO / Indian rules
2. React front end (fall back to a FastAPI-served page)
3. Cost dashboard (fall back to a cost table in the report)

**Never cut:** eval harness, abstention, ablations, the frozen test run, failure analysis.

## Stack

Python 3.11/3.12, FastAPI, Postgres 16 + pgvector (dense) and tsvector (BM25), reciprocal rank fusion, cross-encoder reranker, Docker Compose, GitHub Actions.

Decided by dev-set ablation, not up front: embedding model (bge-small / bge-base / e5), reranker (bge-reranker family), and the small / large LLM pair (provider chosen in Phase 3).

## Run-logging convention

Every eval run writes `eval/runs/<UTC timestamp>.json` (via `eval.runlog.save_run`) with:

- `config`: the full run configuration
- `metrics`: the metric values
- `ops`: latency, tokens, cost
- `git_commit` and `git_dirty`
- `corpus_version`: short SHA-256 of `data/corpus_manifest.json`

Run files are committed. A number in the report without a run file behind it doesn't count.
