"""Tests for src/rethink/compress.py."""

import pytest

from rethink.anchors import LabeledStep, StepLabel
from rethink.compress import compress_trace, SKIP_TOKEN


def _make_step(index: int, text: str, label: StepLabel, reason: str = "") -> LabeledStep:
    return LabeledStep(index=index, text=text, label=label, reason=reason)


# ---------- Contiguous NOISE becomes single [SKIP] ----------

class TestNoiseCollapsing:
    def test_single_noise_becomes_skip(self):
        steps = [
            _make_step(0, "anchor text", StepLabel.ANCHOR),
            _make_step(1, "noisy", StepLabel.NOISE),
            _make_step(2, "anchor end", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert SKIP_TOKEN in result
        assert result.count(SKIP_TOKEN) == 1

    def test_contiguous_noise_produces_one_skip(self):
        steps = [
            _make_step(0, "anchor", StepLabel.ANCHOR),
            _make_step(1, "noise A", StepLabel.NOISE),
            _make_step(2, "noise B", StepLabel.NOISE),
            _make_step(3, "noise C", StepLabel.NOISE),
            _make_step(4, "anchor end", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert result.count(SKIP_TOKEN) == 1

    def test_non_contiguous_noise_produces_multiple_skips(self):
        steps = [
            _make_step(0, "anchor", StepLabel.ANCHOR),
            _make_step(1, "noise A", StepLabel.NOISE),
            _make_step(2, "middle anchor", StepLabel.ANCHOR),
            _make_step(3, "noise B", StepLabel.NOISE),
            _make_step(4, "anchor end", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert result.count(SKIP_TOKEN) == 2

    def test_no_noise_no_skip(self):
        steps = [
            _make_step(0, "anchor A", StepLabel.ANCHOR),
            _make_step(1, "undecided B", StepLabel.UNDECIDED),
            _make_step(2, "anchor C", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert SKIP_TOKEN not in result


# ---------- Budget enforcement (max_retain_ratio) ----------

class TestBudgetEnforcement:
    def test_tight_budget_trims_undecided(self):
        """A tight budget should cause UNDECIDED steps to be trimmed."""
        steps = [
            _make_step(0, "A" * 100, StepLabel.ANCHOR),
            _make_step(1, "B" * 100, StepLabel.UNDECIDED),
            _make_step(2, "C" * 100, StepLabel.UNDECIDED),
            _make_step(3, "D" * 100, StepLabel.UNDECIDED),
        ]
        # Total chars = 400, budget = 400 * 0.3 = 120
        result = compress_trace(steps, max_retain_ratio=0.3)
        # The anchor (100 chars) must stay; at most one UNDECIDED can fit
        assert "A" * 100 in result
        # At least some undecided should be replaced with SKIP
        assert SKIP_TOKEN in result

    def test_generous_budget_keeps_all(self):
        steps = [
            _make_step(0, "anchor", StepLabel.ANCHOR),
            _make_step(1, "undecided", StepLabel.UNDECIDED),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert "anchor" in result
        assert "undecided" in result
        assert SKIP_TOKEN not in result

    def test_undecided_trimmed_from_end_first(self):
        """Undecided steps should be trimmed from the end first."""
        steps = [
            _make_step(0, "A" * 50, StepLabel.ANCHOR),
            _make_step(1, "B" * 50, StepLabel.UNDECIDED),
            _make_step(2, "C" * 50, StepLabel.UNDECIDED),
            _make_step(3, "D" * 50, StepLabel.UNDECIDED),
        ]
        # budget = 200 * 0.5 = 100; anchor=50, so room for one undecided=50
        result = compress_trace(steps, max_retain_ratio=0.5)
        # Step 1 (earliest undecided) should survive, steps 2 and 3 trimmed
        assert "B" * 50 in result
        # At least step 3 should be gone (trimmed from end first)
        parts = result.split("\n\n")
        # The retained order should still have anchor first
        assert parts[0] == "A" * 50


# ---------- ANCHOR steps are never removed ----------

class TestAnchorNeverRemoved:
    def test_anchors_survive_tight_budget(self):
        """Even with a very tight budget, ANCHOR steps must remain."""
        steps = [
            _make_step(0, "A" * 200, StepLabel.ANCHOR),
            _make_step(1, "B" * 200, StepLabel.ANCHOR),
            _make_step(2, "C" * 200, StepLabel.UNDECIDED),
        ]
        # budget = 600 * 0.1 = 60, but anchor chars = 400 which exceeds it
        result = compress_trace(steps, max_retain_ratio=0.1)
        assert "A" * 200 in result
        assert "B" * 200 in result

    def test_noise_never_retained_even_with_big_budget(self):
        """NOISE steps are always removed regardless of budget."""
        steps = [
            _make_step(0, "anchor", StepLabel.ANCHOR),
            _make_step(1, "noisy", StepLabel.NOISE),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        assert "noisy" not in result
        assert SKIP_TOKEN in result


# ---------- Ordering preservation ----------

class TestOrderingPreservation:
    def test_output_order_matches_input_order(self):
        steps = [
            _make_step(0, "FIRST", StepLabel.ANCHOR),
            _make_step(1, "noisy", StepLabel.NOISE),
            _make_step(2, "SECOND", StepLabel.ANCHOR),
            _make_step(3, "noisy2", StepLabel.NOISE),
            _make_step(4, "THIRD", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        first_pos = result.index("FIRST")
        second_pos = result.index("SECOND")
        third_pos = result.index("THIRD")
        assert first_pos < second_pos < third_pos

    def test_skip_tokens_in_correct_positions(self):
        steps = [
            _make_step(0, "A", StepLabel.ANCHOR),
            _make_step(1, "n1", StepLabel.NOISE),
            _make_step(2, "B", StepLabel.ANCHOR),
            _make_step(3, "n2", StepLabel.NOISE),
            _make_step(4, "C", StepLabel.ANCHOR),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        parts = result.split("\n\n")
        assert parts == ["A", SKIP_TOKEN, "B", SKIP_TOKEN, "C"]


# ---------- All noise trace ----------

class TestAllNoise:
    def test_all_noise_except_first_anchor(self):
        steps = [
            _make_step(0, "anchor", StepLabel.ANCHOR),
            _make_step(1, "n1", StepLabel.NOISE),
            _make_step(2, "n2", StepLabel.NOISE),
        ]
        result = compress_trace(steps, max_retain_ratio=1.0)
        parts = result.split("\n\n")
        assert parts == ["anchor", SKIP_TOKEN]


# ---------- Empty input ----------

class TestEmptyInput:
    def test_empty_steps(self):
        result = compress_trace([], max_retain_ratio=0.6)
        assert result == ""

    def test_single_anchor_step(self):
        steps = [_make_step(0, "only", StepLabel.ANCHOR)]
        result = compress_trace(steps, max_retain_ratio=0.6)
        assert result == "only"
