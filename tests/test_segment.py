"""Tests for src/rethink/segment.py."""

import pytest

from rethink.segment import segment_trace, is_code_step


# ---------- Transition-marker splitting ----------

class TestTransitionMarkerSplitting:
    def test_basic_markers_split(self):
        """Trace with transition markers should split at each marker."""
        trace = (
            "First, let me think about this problem.\n"
            "Wait, I think there is a simpler way.\n"
            "Actually, yes, the answer is 42.\n"
            "Therefore, we conclude 42."
        )
        steps = segment_trace(trace)
        # Should produce at least 4 steps (one per marker)
        assert len(steps) >= 4
        assert steps[0].startswith("First")
        assert any("Wait" in s for s in steps)
        assert any("Actually" in s for s in steps)
        assert any("Therefore" in s for s in steps)

    def test_marker_case_insensitive(self):
        """Markers should match regardless of case."""
        trace = (
            "Some start.\n"
            "wait, let me reconsider.\n"
            "ACTUALLY, this is better.\n"
            "therefore, done."
        )
        steps = segment_trace(trace)
        assert len(steps) >= 3

    def test_multiple_same_marker(self):
        """Multiple occurrences of the same marker should each trigger a split."""
        trace = (
            "First, we note x=1.\n"
            "Wait, that is wrong.\n"
            "Wait, no, the first was right.\n"
            "Wait, I need to check again."
        )
        steps = segment_trace(trace)
        assert len(steps) >= 4


# ---------- Fallback to blank lines ----------

class TestBlankLineFallback:
    def test_blank_line_split_when_few_markers(self):
        """When there are fewer than 3 markers, blank lines become split points."""
        trace = (
            "Here is some reasoning.\n"
            "\n"
            "More reasoning after blank line.\n"
            "\n"
            "Final conclusion."
        )
        steps = segment_trace(trace)
        assert len(steps) >= 3
        assert steps[0].startswith("Here")
        assert steps[-1].startswith("Final")

    def test_sentence_boundary_fallback(self):
        """When both markers and blank lines are scarce, sentence boundaries are used."""
        trace = "Statement one. Statement two. Statement three. Statement four."
        steps = segment_trace(trace)
        assert len(steps) >= 3


# ---------- Code fence protection ----------

class TestCodeFenceProtection:
    def test_markers_inside_code_fence_ignored(self):
        """Transition markers inside code fences should NOT trigger splits."""
        trace = (
            "First, here is some code:\n"
            "```\n"
            "Wait, this is code\n"
            "Actually this too\n"
            "Therefore code\n"
            "```\n"
            "Now, back to reasoning.\n"
            "Finally, done."
        )
        steps = segment_trace(trace)
        # The Wait/Actually/Therefore inside the fence must not create splits.
        # But First/Now/Finally outside should.
        code_in_any_step = any("```" in s for s in steps)
        assert code_in_any_step, "Code fence content should survive in some step"

        # Markers inside code fence should stay together with the fence
        for s in steps:
            if "```" in s:
                assert "Wait, this is code" in s or "Actually this too" in s

    def test_unclosed_code_fence(self):
        """An unclosed code fence should not cause errors."""
        trace = (
            "First, intro.\n"
            "```\n"
            "Wait, inside code\n"
            "No closing fence"
        )
        steps = segment_trace(trace)
        assert len(steps) >= 1


# ---------- Edge cases ----------

class TestEdgeCases:
    def test_empty_trace(self):
        """Empty trace returns empty list."""
        assert segment_trace("") == []

    def test_whitespace_only_trace(self):
        """Whitespace-only trace returns empty list."""
        assert segment_trace("   \n\n  ") == []

    def test_single_sentence(self):
        """A trace that is a single sentence stays as one step."""
        trace = "The answer is 42"
        steps = segment_trace(trace)
        assert len(steps) == 1
        assert steps[0] == "The answer is 42"

    def test_very_long_step_no_markers(self):
        """A long trace with no markers, blank lines, or sentence ends stays as one step."""
        trace = "a" * 10_000
        steps = segment_trace(trace)
        assert len(steps) == 1
        assert len(steps[0]) == 10_000

    def test_ordering_preserved(self):
        """Steps must appear in the original order."""
        trace = (
            "First, A.\n"
            "Wait, B.\n"
            "Actually, C.\n"
            "Therefore, D."
        )
        steps = segment_trace(trace)
        texts = " ".join(steps)
        assert texts.index("A") < texts.index("B") < texts.index("C") < texts.index("D")


# ---------- is_code_step helper ----------

class TestIsCodeStep:
    def test_with_code_fence(self):
        assert is_code_step("some text\n```\ncode\n```") is True

    def test_without_code_fence(self):
        assert is_code_step("just plain text") is False

    def test_inline_backticks_not_fence(self):
        assert is_code_step("use `x=1` in your code") is False
