"""
Test suite for the reflection + revision module

Run with: python -m pytest tests/test_reflection.py -v
Or directly: python tests/test_reflection.py

All LLM calls are mocked - no API keys or network access required.
"""

import os
import sys
import asyncio
from pathlib import Path
from unittest.mock import patch, MagicMock, AsyncMock

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Dummy keys so module-level provider/Firecrawl initialization succeeds
os.environ.setdefault("OPENAI_KEY", "test-key")
os.environ.setdefault("FIRECRAWL_KEY", "test-key")
# Newer firecrawl-py versions reject api_url=None at client construction
os.environ.setdefault("FIRECRAWL_BASE_URL", "https://api.firecrawl.dev")

from src.reflection import (
    ReflectionFeedback,
    format_evidence,
    reflect_on_report,
    revise_report,
    reflection_enabled,
)

try:
    from src.deep_research import write_final_report
    DEEP_RESEARCH_AVAILABLE = True
except ImportError as e:
    print(f"Note: src.deep_research not importable ({e}), skipping integration tests")
    DEEP_RESEARCH_AVAILABLE = False


SAMPLE_LEARNINGS = [
    "ChemCrow synthesized 29 organosilicon compounds using GPT-4 and 18 chemistry tools.",
    "GNoME predicted 380,000 stable crystal structures.",
]

SAMPLE_PROVENANCE = [
    {
        "learning": "ChemCrow synthesized 29 organosilicon compounds using GPT-4 and 18 chemistry tools.",
        "source_url": "https://www.nature.com/articles/example",
        "source_snippet": "ChemCrow autonomously synthesized 29 organosilicon compounds.",
        "confidence": None,
    }
]

SAMPLE_FEEDBACK_DICT = {
    "coverage_gaps": ["The report does not discuss crystal structure prediction."],
    "unsupported_claims": ["The claim about Phase III trials has no supporting evidence."],
    "citation_issues": ["The 380,000 figure is attributed to the wrong source."],
    "redundant_citations": ["The synthesis sentence cites [1] which adds no support beyond [0]."],
    "contradictions": [],
    "revision_instructions": [
        "Add a section on GNoME using the crystal structure learning.",
        "Remove the Phase III claim.",
    ],
    "needs_revision": True,
}


def test_feedback_roundtrip():
    """ReflectionFeedback from_dict/to_dict roundtrip and has_issues"""
    print("\n" + "=" * 60)
    print("TEST 1: ReflectionFeedback dataclass")
    print("=" * 60)

    feedback = ReflectionFeedback.from_dict(SAMPLE_FEEDBACK_DICT)
    assert feedback.needs_revision is True
    assert feedback.has_issues() is True
    assert len(feedback.revision_instructions) == 2
    assert feedback.to_dict() == SAMPLE_FEEDBACK_DICT, "Roundtrip should preserve all fields"

    # Missing keys tolerated
    empty = ReflectionFeedback.from_dict({})
    assert empty.needs_revision is False
    assert empty.has_issues() is False
    assert empty.coverage_gaps == []

    print("✓ Test passed: dataclass roundtrip and defaults work")


def test_format_evidence():
    """Evidence formatting includes learnings, provenance and URLs"""
    print("\n" + "=" * 60)
    print("TEST 2: format_evidence")
    print("=" * 60)

    text = format_evidence(
        SAMPLE_LEARNINGS,
        SAMPLE_PROVENANCE,
        visited_urls=["https://example.com/a"],
    )
    assert "ChemCrow synthesized 29 organosilicon compounds" in text
    assert "https://www.nature.com/articles/example" in text
    assert "<supporting_snippet>" in text
    # Learning without provenance still appears
    assert "GNoME predicted 380,000 stable crystal structures." in text
    assert "https://example.com/a" in text

    print("✓ Test passed: evidence formatted with provenance and URLs")


def test_reflect_on_report_parses_feedback():
    """reflect_on_report turns the LLM response into typed feedback"""
    print("\n" + "=" * 60)
    print("TEST 3: reflect_on_report")
    print("=" * 60)

    with patch("src.reflection.generate_object") as mock_generate, \
         patch("src.reflection.parse_response", return_value=SAMPLE_FEEDBACK_DICT):
        feedback = asyncio.run(reflect_on_report(
            query="What did AI agents achieve in chemistry?",
            draft_report="# Draft\nSome claims.",
            learnings=SAMPLE_LEARNINGS,
            learnings_with_provenance=SAMPLE_PROVENANCE,
            visited_urls=["https://example.com/a"],
        ))

    assert isinstance(feedback, ReflectionFeedback)
    assert feedback.needs_revision is True
    assert feedback.citation_issues == ["The 380,000 figure is attributed to the wrong source."]

    # The prompt sent to the LLM must contain question, draft and evidence
    user_prompt = mock_generate.call_args[0][1]
    assert "What did AI agents achieve in chemistry?" in user_prompt
    assert "# Draft" in user_prompt
    assert "ChemCrow" in user_prompt

    print("✓ Test passed: feedback parsed and prompt contains question/draft/evidence")


def test_reflect_error_returns_empty_feedback():
    """LLM failure during reflection degrades to empty feedback"""
    print("\n" + "=" * 60)
    print("TEST 4: reflect_on_report error handling")
    print("=" * 60)

    with patch("src.reflection.generate_object", side_effect=RuntimeError("boom")):
        feedback = asyncio.run(reflect_on_report(
            query="q", draft_report="draft", learnings=SAMPLE_LEARNINGS,
        ))

    assert feedback.needs_revision is False
    assert not feedback.has_issues()

    print("✓ Test passed: reflection errors fall back to no-op feedback")


def test_revise_report_applies_feedback():
    """revise_report returns the revised markdown from the LLM"""
    print("\n" + "=" * 60)
    print("TEST 5: revise_report")
    print("=" * 60)

    feedback = ReflectionFeedback.from_dict(SAMPLE_FEEDBACK_DICT)
    revised_dict = {"revised_report_markdown": "# Revised Report\nFixed content."}

    with patch("src.reflection.generate_object") as mock_generate, \
         patch("src.reflection.parse_response", return_value=revised_dict):
        revised = asyncio.run(revise_report(
            query="q",
            draft_report="# Draft",
            feedback=feedback,
            learnings=SAMPLE_LEARNINGS,
            learnings_with_provenance=SAMPLE_PROVENANCE,
        ))

    assert revised == "# Revised Report\nFixed content."
    user_prompt = mock_generate.call_args[0][1]
    assert "Remove the Phase III claim." in user_prompt, "Feedback must reach the revision prompt"

    print("✓ Test passed: revision applies structured feedback")


def test_revise_report_skips_when_no_issues():
    """revise_report is a no-op (no LLM call) when feedback is clean"""
    print("\n" + "=" * 60)
    print("TEST 6: revise_report no-op on clean feedback")
    print("=" * 60)

    clean = ReflectionFeedback()
    with patch("src.reflection.generate_object") as mock_generate:
        result = asyncio.run(revise_report(
            query="q", draft_report="# Draft", feedback=clean, learnings=[],
        ))

    assert result == "# Draft"
    mock_generate.assert_not_called()

    print("✓ Test passed: clean feedback keeps draft without an LLM call")


def test_revise_error_keeps_draft():
    """LLM failure during revision keeps the draft"""
    print("\n" + "=" * 60)
    print("TEST 7: revise_report error handling")
    print("=" * 60)

    feedback = ReflectionFeedback.from_dict(SAMPLE_FEEDBACK_DICT)
    with patch("src.reflection.generate_object", side_effect=RuntimeError("boom")):
        result = asyncio.run(revise_report(
            query="q", draft_report="# Draft", feedback=feedback, learnings=[],
        ))

    assert result == "# Draft"

    print("✓ Test passed: revision errors fall back to the draft")


def test_reflection_enabled_flag():
    """USE_REFLECTION env var controls the default"""
    print("\n" + "=" * 60)
    print("TEST 8: reflection_enabled flag")
    print("=" * 60)

    with patch.dict(os.environ, {"USE_REFLECTION": "true"}):
        assert reflection_enabled() is True
    with patch.dict(os.environ, {"USE_REFLECTION": "false"}):
        assert reflection_enabled() is False
    with patch.dict(os.environ):
        os.environ.pop("USE_REFLECTION", None)
        assert reflection_enabled() is False, "Baseline (disabled) must be the default"

    print("✓ Test passed: flag defaults to disabled baseline")


def test_baseline_pipeline_unchanged_when_disabled():
    """write_final_report with use_reflection=False never touches reflection"""
    print("\n" + "=" * 60)
    print("TEST 9: baseline write_final_report (reflection off)")
    print("=" * 60)

    if not DEEP_RESEARCH_AVAILABLE:
        print("⚠ Skipped: src.deep_research not importable")
        return

    draft_dict = {"report_markdown": "# Baseline Report\nBody."}
    with patch("src.deep_research.generate_object"), \
         patch("src.deep_research.parse_response", return_value=draft_dict), \
         patch("src.reflection.reflect_on_report", new_callable=AsyncMock) as mock_reflect:
        report = asyncio.run(write_final_report(
            prompt="q",
            learnings=SAMPLE_LEARNINGS,
            visited_urls=["https://example.com/a"],
            use_reflection=False,
        ))

    mock_reflect.assert_not_called()
    assert report.startswith("# Baseline Report")
    assert "## Sources" in report and "https://example.com/a" in report

    print("✓ Test passed: baseline path identical, reflection never invoked")


def test_reflection_pipeline_end_to_end():
    """write_final_report with use_reflection=True runs draft → reflect → revise"""
    print("\n" + "=" * 60)
    print("TEST 10: write_final_report with reflection enabled")
    print("=" * 60)

    if not DEEP_RESEARCH_AVAILABLE:
        print("⚠ Skipped: src.deep_research not importable")
        return

    draft_dict = {"report_markdown": "# Draft Report\nBody."}
    feedback = ReflectionFeedback.from_dict(SAMPLE_FEEDBACK_DICT)

    with patch("src.deep_research.generate_object"), \
         patch("src.deep_research.parse_response", return_value=draft_dict), \
         patch("src.reflection.reflect_on_report", new_callable=AsyncMock, return_value=feedback) as mock_reflect, \
         patch("src.reflection.revise_report", new_callable=AsyncMock, return_value="# Revised Report\nBetter body.") as mock_revise:
        report = asyncio.run(write_final_report(
            prompt="q",
            learnings=SAMPLE_LEARNINGS,
            visited_urls=["https://example.com/a"],
            learnings_with_provenance=SAMPLE_PROVENANCE,
            use_reflection=True,
        ))

    mock_reflect.assert_called_once()
    mock_revise.assert_called_once()
    # Revision received the draft body and the reflection feedback
    assert mock_revise.call_args.kwargs["draft_report"] == "# Draft Report\nBody."
    assert mock_revise.call_args.kwargs["feedback"] is feedback
    # Final report is the revised body with the usual appended sections
    assert report.startswith("# Revised Report")
    assert "## Sources" in report and "https://example.com/a" in report

    print("✓ Test passed: reflection pipeline is draft → reflect → revise → final")


def run_all_tests():
    """Run all tests"""
    print("\n" + "=" * 60)
    print("REFLECTION MODULE TEST SUITE")
    print("=" * 60)

    tests = [
        test_feedback_roundtrip,
        test_format_evidence,
        test_reflect_on_report_parses_feedback,
        test_reflect_error_returns_empty_feedback,
        test_revise_report_applies_feedback,
        test_revise_report_skips_when_no_issues,
        test_revise_error_keeps_draft,
        test_reflection_enabled_flag,
        test_baseline_pipeline_unchanged_when_disabled,
        test_reflection_pipeline_end_to_end,
    ]

    try:
        for test in tests:
            test()
        print("\n" + "=" * 60)
        print("✓ ALL TESTS PASSED")
        print("=" * 60 + "\n")
        return True
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        return False
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
