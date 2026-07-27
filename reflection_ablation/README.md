# Reflection Ablation on OpenProvHop

[中文版说明 → 说明.txt](说明.txt)

This is the first original building block of the project: adding a
**reflection + revision** pipeline to the open-source deep-research system
OpenProvHop, and proving its effect on **citation correctness** with a
controlled ablation experiment. The methodology that later became the whole
`plan_gen` chain — reflection quality gates, negative-control sealing,
single-variable ablation attribution — originated here.

## The idea in plain words

A vanilla OpenProvHop report is a *retriever's first draft* — search, distill,
write, all in one pass, with nobody double-checking. What we added is one
sentence long: **self-review the draft against the evidence, then revise, before
delivering.** The review checks five problem classes sentence by sentence
(coverage gaps, unsupported claims, citation errors, redundant citations,
contradictions); the revision touches only the flagged spots and silently falls
back to the original draft on any failure — it never overreaches.

How do we prove this step actually helps? The key design is **shared evidence
across both arms**: each question is retrieved *once*; the baseline arm and the
reflection arm receive the identical evidence, so the only difference between
them is the reflection step itself — any performance gap is cleanly
attributable to reflection. Result: on watermark questions, citation
correctness rose from **60.0 / 64.3 (baseline) to 70.0 / 73.3 (reflection)**.

Equally important is the *failure* result: on metrics-plan questions both arms
scored ≈ 6. This exposed a **question-type boundary of sentence-level NLI
evaluation** — it only suits narrow factual topics and systematically fails on
compound plan/survey-style sentences. A negative result turned into a
methodological finding.

## Mechanism (code lives at the repo root, unmoved)

| File | Role |
|---|---|
| `src/reflection.py` | Reflection + revision proper: five-class checks, 0-indexed evidence to prevent citation renumbering, format-preserving revision, silent fallback on error |
| `src/deep_research.py` | Integration point: inside `write_final_report`, after the draft, before the provenance appendix; `USE_REFLECTION` switch, **off by default**. Covers the CLI, the REST API and the benchmark runner; the **web dashboard is not covered** (it builds its report via a separate path and never calls the reflection pass) |
| `run_benchmark.py` | Two-arm batch runner: one retrieval per question, both arms share the evidence; emits ScholarQABench-format predictions |
| `tests/test_reflection.py` | Sealing unit tests (10 cases, fully mocked, zero network): lock the premise "switch defaults off; the baseline path never touches reflection code" |
| `examples/example_reflection.py` | Live demo: a draft with 4 planted errors (number contradiction / fabricated fact / wrong attribution / coverage gap) — watch reflection catch and revision fix them |

## Experiment protocol (frozen 2026-07-07)

- One retrieval per question; both arms share the same evidence (the root of attribution).
- Evidence context window: 750 characters. Body is plain paragraphs; every
  sentence carries 0-indexed citation markers (before the period, ≤ 2 per sentence).
- Revision hard bans: no citation renumbering; no introducing headings/lists
  (07-08 patch).
- Incremental write-out after every question (a crash loses nothing finished).
- Output format: `predictions_baseline.json` / `predictions_reflection.json`
  (ScholarQABench-compatible; `ctxs` carry the evidence-window text).

## Evaluation & results (this folder)

Evaluator: ScholarQABench's `citation_correctness_eval.py` (external repo) —
sentence-level NLI judging "is this sentence supported by the citations it
carries". The NLI judge `osunlp/attrscore-flan-t5-xl` is loaded on **CPU in
float32** (a 4 GB laptop GPU cannot hold it); this is the only modification to
the official script.

| Question set (`questions/`) | Result (`results/`, incl. `.score_post_fix`) |
|---|---|
| `question_watermark.json` (watermark) | baseline 60.0 / 64.3 → reflection **70.0 / 73.3** — clean win (official v4 round) |
| `question_metrics.json` (metrics-plan) | both arms ≈ 6 → **question-type boundary finding**: sentence-level NLI systematically fails on plan/survey-style compound sentences; such questions need rubric-based evaluation |
| `benchmark_questions.json` (5-question set) | reserved for the scaled batch run (to-do) |

Known limitations, recorded honestly as research findings: reflection's
instruction-following is not 100%; a single review pass misses some issues; the
"evidence excerpt ↔ original web page" layer is not verified.

## Model stack (clarification: no Anthropic model is called anywhere)

| Stage | Model & channel |
|---|---|
| Report generation / reflection / revision | `deepseek/deepseek-r1-0528` via OpenRouter (OpenAI-compatible SDK with a swapped base URL) |
| Provider fallback chain | `CUSTOM_MODEL` → OpenRouter r1 (free) → NVIDIA llama-3.1-70b → Fireworks r1 → OpenAI gpt-4o-mini (auto-selected in `providers.py`) |
| Web search & scraping | Firecrawl API (not an LLM) |
| Evaluation NLI judge | `osunlp/attrscore-flan-t5-xl`, local CPU inference |
| Downstream `plan_gen` chain | the same deepseek-r1-0528 via OpenRouter |

## Relation to plan_gen

This ablation is the methodological origin: "draft, self-review, revise" grew
into the reflection quality gates of every plan_gen station; "shared evidence,
single-variable attribution" grew into the negative-control sealing culture;
"`USE_REFLECTION` defaults off to protect the baseline" grew into "every new
gate is sealed before it goes on duty". The education review this pipeline
produced (`report.md`) is also the source input of plan_gen's education case —
the two research lines converge in `cases/education`.