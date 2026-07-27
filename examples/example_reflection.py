"""
Live example for the reflection + revision module.

Runs reflect_on_report() and revise_report() against a real LLM using a
sample draft report with deliberately planted problems, so you can see the
reflection step catch them and the revision step fix them.

Requires an LLM API key in .env.local (e.g. OPEN_ROUTER_KEY).
Does NOT call Firecrawl - no research is performed.

Run: python examples/example_reflection.py
"""

import sys
import json
import asyncio
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.reflection import reflect_on_report, revise_report


QUESTION = "What have AI agents concretely achieved in chemistry and materials science?"

# Evidence the report is allowed to rely on
LEARNINGS = [
    "ChemCrow (Bran et al., Nature Machine Intelligence 2024) autonomously synthesized "
    "29 organosilicon compounds (8 novel) using GPT-4 and 18 chemistry tools on the IBM RoboRXN platform.",
    "Coscientist (Boiko et al., Nature 2023) designed and executed multi-step "
    "palladium-catalyzed cross-coupling reactions autonomously.",
    "DeepMind GNoME (Merchant et al., Nature 2023) predicted 380,000 stable crystal "
    "structures, though fewer than 5% have been experimentally validated.",
    "Insilico Medicine's ISM001-055 became the first AI-invented small molecule to reach "
    "Phase II clinical trials in 2024.",
]

PROVENANCE = [
    {
        "learning": LEARNINGS[0],
        "source_url": "https://www.nature.com/articles/s42256-024-00832-8",
        "source_snippet": "ChemCrow autonomously planned and executed the syntheses of 29 "
                          "organosilicon compounds, 8 of which were novel, on the RoboRXN platform.",
        "confidence": None,
    },
    {
        "learning": LEARNINGS[2],
        "source_url": "https://www.nature.com/articles/s41586-023-06735-9",
        "source_snippet": "GNoME identified 380,000 materials on the convex hull of stability; "
                          "experimental validation so far covers under 5% of the predictions.",
        "confidence": None,
    },
]

# Draft with four planted problems:
#   1. Wrong number (92 vs 29 in the evidence) - contradiction
#   2. "deployed in over 500 pharmaceutical companies" - unsupported claim
#   3. GNoME attributed to OpenAI instead of DeepMind - citation/support issue
#   4. Coscientist and ISM001-055 never mentioned - coverage gap
DRAFT_REPORT = """# AI Agents in Chemistry and Materials Science

## Autonomous Synthesis

ChemCrow, a GPT-4 based agent with 18 chemistry tools, autonomously synthesized
92 organosilicon compounds on the IBM RoboRXN platform. The system has since been
deployed in over 500 pharmaceutical companies worldwide.

## Materials Discovery

OpenAI's GNoME model predicted 380,000 stable crystal structures, a landmark
result in computational materials science.
"""


async def main():
    print("=" * 70)
    print("STEP 1: Reflection - critique the draft against the evidence")
    print("=" * 70)

    feedback = await reflect_on_report(
        query=QUESTION,
        draft_report=DRAFT_REPORT,
        learnings=LEARNINGS,
        learnings_with_provenance=PROVENANCE,
    )

    print("\nStructured feedback JSON:\n")
    print(json.dumps(feedback.to_dict(), indent=2, ensure_ascii=False))

    print("\n" + "=" * 70)
    print("STEP 2: Revision - rewrite the draft using the feedback")
    print("=" * 70 + "\n")

    revised = await revise_report(
        query=QUESTION,
        draft_report=DRAFT_REPORT,
        feedback=feedback,
        learnings=LEARNINGS,
        learnings_with_provenance=PROVENANCE,
    )

    print("Revised report:\n")
    print(revised)

    print("\n" + "=" * 70)
    print("What to check:")
    print("  - 92 -> 29 organosilicon compounds corrected?")
    print("  - '500 pharmaceutical companies' claim removed?")
    print("  - GNoME re-attributed from OpenAI to DeepMind?")
    print("  - Coscientist and ISM001-055 added (coverage gaps)?")
    print("=" * 70)


if __name__ == "__main__":
    asyncio.run(main())
