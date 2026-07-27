"""
Batch-run OpenProvHop on benchmark questions and emit ScholarQABench-format
prediction files for a baseline vs reflection ablation study.

For each question:
  1. deep_research() runs ONCE - both arms share the same evidence, so the
     only difference between the two output files is the reflection step
  2. a cited draft report is generated: every factual sentence carries
     0-based citation markers [i] pointing into the ctxs list (the indexing
     convention of ScholarQABench citation_correctness_eval.py)
  3. arm A (baseline): the draft as-is
  4. arm B (reflection): the draft after reflect_on_report + revise_report
  5. both are written as {"question", "input", "output", "ctxs"} records

Outputs (in --out-dir):
  predictions_baseline.json    - for citation_correctness_eval.py --citations
  predictions_reflection.json  - same format, reflection arm
  raw_evidence.json            - learnings + provenance per question (debug)

Usage:
  # Real run (uses Firecrawl + LLM credits; start small)
  python run_benchmark.py --questions questions.json --breadth 2 --depth 1

  # Dry run: canned evidence, no Firecrawl, verifies generation + conversion
  python run_benchmark.py --dry-run

questions.json format: either a JSON list of strings, or a list of objects
with an "input" field (ScholarQABench data files work directly).
"""

import os
import json
import asyncio
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional

from dotenv import load_dotenv
load_dotenv(Path(__file__).parent / ".env.local")

from src.ai.providers import generate_object, trim_prompt, parse_response
from src.prompt import system_prompt
from src.reflection import reflect_on_report, revise_report


def log(*args):
    """Helper function for consistent logging"""
    print(*args)


MAX_CTXS = 20

CITED_REPORT_SCHEMA = {
    "type": "object",
    "properties": {
        "report_markdown": {
            "type": "string",
            "description": "The research report in Markdown with [i] citation markers"
        }
    },
    "required": ["report_markdown"]
}


def build_ctxs(learnings_with_provenance: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Build the ScholarQABench ctxs list from provenance records.

    Each entry has "title" (source URL) and "text" (the evidence passage -
    the larger source_context when available, else the snippet). Records
    without usable evidence text are dropped; duplicates (same learning)
    are removed; the list is capped at MAX_CTXS.
    """
    ctxs = []
    seen = set()
    for record in learnings_with_provenance or []:
        learning = record.get("learning", "")
        if not learning or learning in seen:
            continue
        seen.add(learning)
        text = record.get("source_context") or record.get("source_snippet") or ""
        if not text or text == "Source document not available":
            continue
        ctxs.append({
            "title": record.get("source_url", "Unknown source"),
            "text": text,
            "learning": learning,
        })
        if len(ctxs) >= MAX_CTXS:
            break
    return ctxs


def format_numbered_evidence(ctxs: List[Dict[str, str]]) -> str:
    """Format the ctxs list as numbered evidence blocks for the report prompt"""
    blocks = []
    for i, ctx in enumerate(ctxs):
        blocks.append(
            f"[{i}]\nFinding: {ctx['learning']}\nSource passage: {ctx['text']}\n"
        )
    return "\n".join(blocks)


async def write_cited_report(question: str, ctxs: List[Dict[str, str]]) -> str:
    """
    Generate a report where every factual sentence carries [i] citation
    markers referencing the numbered evidence list (0-based, matching ctxs).
    """
    evidence_text = format_numbered_evidence(ctxs)

    prompt = trim_prompt(
        f"Write a research answer to the question below, using ONLY the "
        f"numbered evidence provided.\n\n"
        f"Citation rules (strict - the answer is scored by an automatic "
        f"sentence-level citation checker):\n"
        f"1. EVERY sentence MUST end with citation markers like [0] or [1][3] "
        f"pointing to the evidence items that support it. The numbering starts at 0. "
        f"No sentence may be left without a citation.\n"
        f"2. Cite ONLY the 1-2 evidence items that most directly support the "
        f"sentence. Never pad a sentence with extra citations - every cited item "
        f"must be individually necessary; redundant citations are penalized.\n"
        f"3. Citation markers go BEFORE the sentence-ending period, separated by a "
        f"space: '... defeat the mark [1][5].' NEVER after the period ('....[1][5]') - "
        f"markers after the period get attributed to the wrong sentence.\n"
        f"4. Do not state anything that no evidence item supports. Avoid generic "
        f"transition or summary sentences (e.g. 'these achievements represent...') "
        f"- they cannot be cited and will be penalized.\n"
        f"5. Write plain prose paragraphs only: NO headings, NO bullet points, "
        f"NO title line. Roughly 300-600 words.\n"
        f"6. Do not include a references/sources section - the markers are enough.\n\n"
        f"<question>\n{question}\n</question>\n\n"
        f"<evidence>\n{evidence_text}\n</evidence>"
    )

    response = generate_object(system_prompt(), prompt, CITED_REPORT_SCHEMA, timeout=180)
    result = parse_response(response)
    return result.get("report_markdown", "")


async def run_question(
    question: str,
    breadth: int,
    depth: int,
    canned_provenance: Optional[List[Dict[str, Any]]] = None
) -> Optional[Dict[str, Any]]:
    """
    Run one question through research + both report arms.

    Returns dict with keys: question, ctxs, baseline_output, reflection_output,
    learnings, provenance. Returns None if no usable evidence was gathered.
    """
    if canned_provenance is not None:
        provenance = canned_provenance
        learnings = [p["learning"] for p in provenance]
    else:
        from src.deep_research import deep_research
        result = await deep_research(query=question, breadth=breadth, depth=depth)
        learnings = result.learnings
        provenance = result.learnings_with_provenance or []

    ctxs = build_ctxs(provenance)
    if not ctxs:
        log(f"WARNING: no usable evidence for question, skipping: {question[:80]}")
        return None

    log(f"  Evidence: {len(ctxs)} ctxs entries")

    # Draft with citations - this IS the baseline arm
    draft = await write_cited_report(question, ctxs)
    log(f"  Baseline report: {len(draft.split())} words")

    # Reflection arm: critique + revise the same draft against the same evidence
    evidence_learnings = [c["learning"] for c in ctxs]
    evidence_provenance = [
        {"learning": c["learning"], "source_url": c["title"], "source_snippet": c["text"]}
        for c in ctxs
    ]
    feedback = await reflect_on_report(
        query=question,
        draft_report=draft,
        learnings=evidence_learnings,
        learnings_with_provenance=evidence_provenance,
    )
    revised = await revise_report(
        query=question,
        draft_report=draft,
        feedback=feedback,
        learnings=evidence_learnings,
        learnings_with_provenance=evidence_provenance,
    )
    log(f"  Reflection report: {len(revised.split())} words "
        f"(revision {'applied' if revised != draft else 'not needed'})")

    return {
        "question": question,
        "ctxs": [{"title": c["title"], "text": c["text"]} for c in ctxs],
        "baseline_output": draft,
        "reflection_output": revised,
        "learnings": learnings,
        "provenance": provenance,
        "reflection_feedback": feedback.to_dict(),
    }


def load_questions(path: str) -> List[str]:
    """Load questions from a JSON/JSONL file (list of strings or of {input: ...})"""
    p = Path(path)
    if path.endswith(".jsonl"):
        items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        items = json.loads(p.read_text(encoding="utf-8"))
    questions = []
    for item in items:
        if isinstance(item, str):
            questions.append(item)
        elif isinstance(item, dict) and item.get("input"):
            questions.append(item["input"])
        elif isinstance(item, dict) and item.get("question"):
            questions.append(item["question"])
    return questions


DRY_RUN_PROVENANCE = [
    {
        "learning": "ChemCrow (Bran et al., Nature Machine Intelligence 2024) autonomously "
                    "synthesized 29 organosilicon compounds (8 novel) using GPT-4 and 18 "
                    "chemistry tools on the IBM RoboRXN platform.",
        "source_url": "https://www.nature.com/articles/s42256-024-00832-8",
        "source_snippet": "ChemCrow autonomously planned and executed the syntheses of 29 "
                          "organosilicon compounds, 8 of which were novel, on RoboRXN.",
        "source_context": "ChemCrow is a GPT-4 based agent augmented with 18 expert-designed "
                          "chemistry tools spanning reaction prediction, safety checks, and "
                          "literature search. In evaluations, ChemCrow autonomously planned and "
                          "executed the syntheses of 29 organosilicon compounds, 8 of which were "
                          "novel, on the IBM RoboRXN robotic synthesis platform. Human expert "
                          "evaluation preferred ChemCrow over standalone GPT-4 for chemical "
                          "accuracy and task completeness.",
    },
    {
        "learning": "DeepMind GNoME (Merchant et al., Nature 2023) predicted 380,000 stable "
                    "crystal structures, though fewer than 5% have been experimentally validated.",
        "source_url": "https://www.nature.com/articles/s41586-023-06735-9",
        "source_snippet": "GNoME identified 380,000 materials on the convex hull of stability.",
        "source_context": "Graph Networks for Materials Exploration (GNoME) used graph neural "
                          "networks trained on materials data to identify 380,000 crystal "
                          "structures predicted to lie on the convex hull of stability, an "
                          "order-of-magnitude expansion of known stable materials. Experimental "
                          "validation efforts so far cover fewer than 5% of these predictions, "
                          "leaving a substantial simulation-to-laboratory gap.",
    },
    {
        "learning": "Coscientist (Boiko et al., Nature 2023) designed and executed multi-step "
                    "palladium-catalyzed cross-coupling reactions autonomously.",
        "source_url": "https://www.nature.com/articles/s41586-023-06792-0",
        "source_snippet": "Coscientist autonomously designed and executed palladium-catalysed "
                          "cross-coupling reactions.",
        "source_context": "Coscientist, a GPT-4 driven system with web search, documentation "
                          "reading, code execution, and laboratory automation modules, "
                          "autonomously designed, planned, and physically executed multi-step "
                          "palladium-catalysed cross-coupling reactions, demonstrating "
                          "end-to-end autonomous chemical experimentation.",
    },
]


async def main():
    parser = argparse.ArgumentParser(description="OpenProvHop -> ScholarQABench ablation runner")
    parser.add_argument("--questions", help="JSON/JSONL file with questions")
    parser.add_argument("--breadth", type=int, default=2)
    parser.add_argument("--depth", type=int, default=1)
    parser.add_argument("--out-dir", default="benchmark_results")
    parser.add_argument("--dry-run", action="store_true",
                        help="Use canned evidence (no Firecrawl) to verify the pipeline")
    args = parser.parse_args()

    if args.dry_run:
        questions = ["What have AI agents concretely achieved in chemistry and materials science?"]
    elif args.questions:
        questions = load_questions(args.questions)
    else:
        parser.error("Provide --questions FILE or --dry-run")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    baseline_records = []
    reflection_records = []
    raw_records = []

    for i, question in enumerate(questions):
        log(f"\n[{i + 1}/{len(questions)}] {question[:100]}")
        try:
            result = await run_question(
                question,
                breadth=args.breadth,
                depth=args.depth,
                canned_provenance=DRY_RUN_PROVENANCE if args.dry_run else None,
            )
        except Exception as e:
            log(f"  ERROR, skipping question: {e}")
            continue
        if result is None:
            continue

        base = {"question": result["question"], "input": result["question"], "ctxs": result["ctxs"]}
        baseline_records.append({**base, "output": result["baseline_output"]})
        reflection_records.append({**base, "output": result["reflection_output"]})
        raw_records.append(result)

        # Save incrementally so a crash doesn't lose finished questions
        (out_dir / "predictions_baseline.json").write_text(
            json.dumps(baseline_records, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "predictions_reflection.json").write_text(
            json.dumps(reflection_records, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "raw_evidence.json").write_text(
            json.dumps(raw_records, indent=2, ensure_ascii=False), encoding="utf-8")

    log(f"\nDone: {len(baseline_records)}/{len(questions)} questions completed")
    log(f"Output files in {out_dir.resolve()}:")
    log("  predictions_baseline.json / predictions_reflection.json")
    log("\nEvaluate with ScholarQABench:")
    log("  python scripts/citation_correctness_eval.py --f predictions_baseline.json --citations")
    log("  python scripts/citation_correctness_eval.py --f predictions_reflection.json --citations")


if __name__ == "__main__":
    asyncio.run(main())
