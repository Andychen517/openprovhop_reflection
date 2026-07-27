"""
Reflection & Revision Module

Optional post-generation quality pass for research reports:

    question -> deep_research -> draft report -> reflect_on_report -> revise_report -> final report

The reflection step inspects the research question, the draft report and the
available evidence (learnings + provenance records) and returns structured
feedback: coverage gaps, unsupported claims, citation/evidence-support
problems, contradictions, and actionable revision instructions.

The revision step rewrites the draft using that feedback while preserving
supported claims and valid citations and avoiding new unsupported claims.

Enabled via the USE_REFLECTION environment variable (default: false) or the
explicit `use_reflection` argument to write_final_report(), so the original
baseline pipeline runs unchanged for ablation experiments.

Usage:
    from src.reflection import reflect_on_report, revise_report

    feedback = await reflect_on_report(query, draft, learnings, provenance)
    if feedback.needs_revision:
        final = await revise_report(query, draft, feedback, learnings, provenance)
"""

import os
import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field, asdict

from .ai.providers import generate_object, trim_prompt, parse_response
from .prompt import system_prompt


def log(*args):
    """Helper function for consistent logging"""
    print(*args)


def reflection_enabled() -> bool:
    """Whether the optional reflection pipeline is enabled via USE_REFLECTION"""
    return os.getenv("USE_REFLECTION", "false").lower() == "true"


@dataclass
class ReflectionFeedback:
    """
    Structured feedback from the reflection step

    Attributes:
        coverage_gaps: Aspects of the question the draft does not address
        unsupported_claims: Claims in the draft not backed by the evidence
        citation_issues: Citation / evidence-support problems (e.g. a claim
            attributed to a source whose snippet does not support it)
        redundant_citations: Citations attached to a sentence that are not
            individually necessary to support it (over-citation)
        contradictions: Statements that contradict the evidence or each other
        revision_instructions: Concrete, actionable edits for the revision step
        needs_revision: Whether a revision pass is warranted at all
    """
    coverage_gaps: List[str] = field(default_factory=list)
    unsupported_claims: List[str] = field(default_factory=list)
    citation_issues: List[str] = field(default_factory=list)
    redundant_citations: List[str] = field(default_factory=list)
    contradictions: List[str] = field(default_factory=list)
    revision_instructions: List[str] = field(default_factory=list)
    needs_revision: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ReflectionFeedback":
        """Build from a parsed LLM response, tolerating missing keys"""
        def _str_list(key: str) -> List[str]:
            value = data.get(key, [])
            if not isinstance(value, list):
                return [str(value)]
            return [str(item) for item in value]

        return cls(
            coverage_gaps=_str_list("coverage_gaps"),
            unsupported_claims=_str_list("unsupported_claims"),
            citation_issues=_str_list("citation_issues"),
            redundant_citations=_str_list("redundant_citations"),
            contradictions=_str_list("contradictions"),
            revision_instructions=_str_list("revision_instructions"),
            needs_revision=bool(data.get("needs_revision", False)),
        )

    def has_issues(self) -> bool:
        """Whether any problem category is non-empty"""
        return bool(
            self.coverage_gaps
            or self.unsupported_claims
            or self.citation_issues
            or self.redundant_citations
            or self.contradictions
        )


REFLECTION_SCHEMA = {
    "type": "object",
    "properties": {
        "coverage_gaps": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Aspects of the research question that the draft report fails to address or covers too thinly"
        },
        "unsupported_claims": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Specific claims in the draft that are not supported by any provided evidence"
        },
        "citation_issues": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Citation or evidence-support problems, e.g. a claim attributed to a source whose snippet does not actually support it, or missing attribution for a key claim"
        },
        "redundant_citations": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Sentences carrying citations that are not individually necessary - the sentence stays fully supported after removing them (over-citation)"
        },
        "contradictions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Statements in the draft that contradict the evidence or contradict each other"
        },
        "revision_instructions": {
            "type": "array",
            "items": {"type": "string"},
            "description": "Concrete, actionable edit instructions to fix the identified problems, one instruction per item"
        },
        "needs_revision": {
            "type": "boolean",
            "description": "true if the draft has problems worth a revision pass, false if it is fine as-is"
        }
    },
    "required": [
        "coverage_gaps",
        "unsupported_claims",
        "citation_issues",
        "redundant_citations",
        "contradictions",
        "revision_instructions",
        "needs_revision"
    ]
}

REVISION_SCHEMA = {
    "type": "object",
    "properties": {
        "revised_report_markdown": {
            "type": "string",
            "description": "The full revised report in Markdown"
        }
    },
    "required": ["revised_report_markdown"]
}


def format_evidence(
    learnings: List[str],
    learnings_with_provenance: Optional[List[Dict[str, Any]]] = None,
    visited_urls: Optional[List[str]] = None
) -> str:
    """Format the available evidence (learnings + provenance) for the reflection prompt"""
    blocks = []

    # Map learning text -> provenance record so each learning carries its source
    provenance_by_learning: Dict[str, Dict[str, Any]] = {}
    if learnings_with_provenance:
        for record in learnings_with_provenance:
            learning_text = record.get("learning")
            if learning_text:
                provenance_by_learning[learning_text] = record

    # Evidence blocks carry a 0-based index attribute matching the order of
    # the learnings list, so citation markers like [2] in a draft can be
    # resolved unambiguously by the reflection/revision prompts
    seen = set()
    index = 0
    for learning in learnings:
        seen.add(learning)
        record = provenance_by_learning.get(learning)
        if record:
            blocks.append(
                f"<evidence index=\"{index}\">\n<learning>{learning}</learning>\n"
                f"<source_url>{record.get('source_url', '')}</source_url>\n"
                f"<supporting_snippet>{record.get('source_context') or record.get('source_snippet', '')}</supporting_snippet>\n"
                f"</evidence>"
            )
        else:
            blocks.append(f"<evidence index=\"{index}\">\n<learning>{learning}</learning>\n</evidence>")
        index += 1

    # Provenance records for learnings not present in the learnings list
    for learning_text, record in provenance_by_learning.items():
        if learning_text not in seen:
            blocks.append(
                f"<evidence index=\"{index}\">\n<learning>{learning_text}</learning>\n"
                f"<source_url>{record.get('source_url', '')}</source_url>\n"
                f"<supporting_snippet>{record.get('source_context') or record.get('source_snippet', '')}</supporting_snippet>\n"
                f"</evidence>"
            )
            index += 1

    evidence_text = "\n".join(blocks)
    if visited_urls:
        urls_text = "\n".join(visited_urls)
        evidence_text += f"\n\n<visited_urls>\n{urls_text}\n</visited_urls>"

    return evidence_text


async def reflect_on_report(
    query: str,
    draft_report: str,
    learnings: List[str],
    learnings_with_provenance: Optional[List[Dict[str, Any]]] = None,
    visited_urls: Optional[List[str]] = None
) -> ReflectionFeedback:
    """
    Critique a draft report against the research question and available evidence.

    Returns a ReflectionFeedback with the identified problems and actionable
    revision instructions. On any error, returns an empty feedback with
    needs_revision=False so the caller falls back to the draft.
    """
    evidence_text = format_evidence(learnings, learnings_with_provenance, visited_urls)

    prompt = trim_prompt(
        f"You are a critical reviewer of a research report. Given the research question, "
        f"a draft report, and the complete set of evidence the report is allowed to rely on, "
        f"identify problems in the draft. Judge the draft ONLY against the provided evidence - "
        f"do not use outside knowledge to add new facts.\n\n"
        f"Check for:\n"
        f"1. Coverage gaps: parts of the question the draft ignores or treats too thinly given the available evidence.\n"
        f"2. Unsupported claims: claims in the draft that no piece of evidence supports.\n"
        f"3. Citation/evidence-support issues: claims attributed to a source whose snippet does not support them, or key claims missing attribution.\n"
        f"4. Redundant citations: sentences citing evidence items that are not individually necessary - if removing a citation leaves the sentence fully supported, flag it.\n"
        f"5. Contradictions: statements contradicting the evidence or each other.\n\n"
        f"If the draft contains citation markers like [0] or [2], they refer to the "
        f"evidence item whose index attribute equals that number. Indexing is 0-based: "
        f"[0] is the FIRST evidence item and is perfectly valid.\n\n"
        f"Then write concrete, actionable revision instructions (one edit per instruction). "
        f"If the draft is fine, return empty lists and needs_revision=false.\n\n"
        f"<question>\n{query}\n</question>\n\n"
        f"<draft_report>\n{draft_report}\n</draft_report>\n\n"
        f"<available_evidence>\n{evidence_text}\n</available_evidence>"
    )

    try:
        response = generate_object(system_prompt(), prompt, REFLECTION_SCHEMA, timeout=120)
        result = parse_response(response)
        feedback = ReflectionFeedback.from_dict(result)
        log(
            f"Reflection found {len(feedback.coverage_gaps)} coverage gaps, "
            f"{len(feedback.unsupported_claims)} unsupported claims, "
            f"{len(feedback.citation_issues)} citation issues, "
            f"{len(feedback.redundant_citations)} redundant citations, "
            f"{len(feedback.contradictions)} contradictions"
        )
        return feedback
    except Exception as e:
        log(f"Error during reflection: {e}")
        return ReflectionFeedback()


async def revise_report(
    query: str,
    draft_report: str,
    feedback: ReflectionFeedback,
    learnings: List[str],
    learnings_with_provenance: Optional[List[Dict[str, Any]]] = None
) -> str:
    """
    Revise a draft report according to reflection feedback.

    Preserves supported claims and valid citations, removes or qualifies
    unsupported ones, and does not introduce new unsupported claims. Returns
    the draft unchanged if the feedback reports no issues or if revision fails.
    """
    if not (feedback.needs_revision or feedback.has_issues()):
        log("Reflection found no issues, keeping draft report")
        return draft_report

    evidence_text = format_evidence(learnings, learnings_with_provenance)
    feedback_json = json.dumps(feedback.to_dict(), indent=2)

    prompt = trim_prompt(
        f"You are revising a draft research report based on reviewer feedback. "
        f"Apply the revision instructions and fix every problem listed in the feedback.\n\n"
        f"Rules:\n"
        f"1. Preserve claims that are supported by the evidence and their necessary citations - do not delete or weaken them.\n"
        f"2. Remove, correct, or explicitly qualify claims flagged as unsupported or contradictory. Remove citations flagged as redundant while keeping the ones that carry the support.\n"
        f"3. Address coverage gaps ONLY with material from the provided evidence - never invent new facts.\n"
        f"4. Keep the original structure, tone, and formatting wherever the feedback does not require a change. "
        f"If the draft is plain prose paragraphs, any content you add or rewrite must also be plain prose "
        f"sentences with citations - do NOT introduce headings, bullet points, or numbered lists that the draft does not have.\n"
        f"5. Citation markers like [2] refer to the evidence item whose index attribute "
        f"equals that number (0-based, so [0] is the first item). NEVER renumber or "
        f"reassign citation markers - only add or remove them where the feedback requires.\n"
        f"6. Return the complete revised report, not a diff or commentary.\n\n"
        f"<question>\n{query}\n</question>\n\n"
        f"<draft_report>\n{draft_report}\n</draft_report>\n\n"
        f"<reviewer_feedback>\n{feedback_json}\n</reviewer_feedback>\n\n"
        f"<available_evidence>\n{evidence_text}\n</available_evidence>"
    )

    try:
        response = generate_object(system_prompt(), prompt, REVISION_SCHEMA, timeout=180)
        result = parse_response(response)
        revised = result.get("revised_report_markdown", "")
        if not revised:
            log("Warning: Revision returned empty report, keeping draft")
            return draft_report
        log("Draft report revised based on reflection feedback")
        return revised
    except Exception as e:
        log(f"Error during revision, keeping draft report: {e}")
        return draft_report
