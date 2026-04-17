"""Tests for src/rethink/anchors.py."""

import pytest

from rethink.anchors import (
    classify_steps,
    LabeledStep,
    StepLabel,
    _is_plan_step,
    _is_acr_flip,
    _percentile,
)


# ---------- Helpers ----------

def _labels(labeled: list[LabeledStep]) -> list[StepLabel]:
    return [ls.label for ls in labeled]


def _reasons(labeled: list[LabeledStep]) -> list[str]:
    return [ls.reason for ls in labeled]


# ---------- First step is always ANCHOR ----------

class TestFirstStepAnchor:
    def test_first_step_is_anchor(self):
        steps = ["Starting the problem", "Next part", "Final part"]
        eat = [0.1, 0.1, 0.1]
        acr = [None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        assert result[0].label == StepLabel.ANCHOR
        assert result[0].reason == "first-step framing"

    def test_single_step_is_anchor(self):
        steps = ["Only step"]
        eat = [0.5]
        acr = [None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        assert len(result) == 1
        assert result[0].label == StepLabel.ANCHOR


# ---------- Plan detection ----------

class TestPlanDetection:
    def test_let_me_by_using_pattern(self):
        assert _is_plan_step("Let me solve this by using substitution") is True

    def test_i_will_through_pattern(self):
        assert _is_plan_step("I'll approach this through induction") is True

    def test_lets_via_pattern(self):
        assert _is_plan_step("Let's tackle this via the quadratic formula") is True

    def test_plan_colon_pattern(self):
        assert _is_plan_step("Plan: first do X then do Y") is True

    def test_approach_colon_pattern(self):
        assert _is_plan_step("Approach: use dynamic programming") is True

    def test_first_then_pattern(self):
        assert _is_plan_step("First I'll compute the derivative, then integrate, finally simplify") is True

    def test_non_plan_step(self):
        assert _is_plan_step("The answer is 42") is False

    def test_plan_step_becomes_anchor(self):
        steps = ["Starting", "Let me solve this by using algebra", "Next"]
        eat = [0.5, 0.5, 0.5]
        acr = [None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        assert result[1].label == StepLabel.ANCHOR
        assert result[1].reason == "plan generation"


# ---------- ACR flip detection ----------

class TestACRFlip:
    def test_flip_detected(self):
        assert _is_acr_flip(["A", "B"], 1) is True

    def test_no_flip_same_answer(self):
        assert _is_acr_flip(["A", "A"], 1) is False

    def test_no_flip_at_index_zero(self):
        assert _is_acr_flip(["A", "B"], 0) is False

    def test_no_flip_with_none_current(self):
        assert _is_acr_flip(["A", None], 1) is False

    def test_no_flip_with_none_previous(self):
        assert _is_acr_flip([None, "B"], 1) is False

    def test_acr_flip_becomes_anchor(self):
        steps = ["Start", "Middle", "Changed answer"]
        eat = [0.5, 0.5, 0.5]
        acr = ["A", "A", "B"]  # flip at index 2
        result = classify_steps(steps, eat, acr, t_rec=None)
        assert result[2].label == StepLabel.ANCHOR
        assert result[2].reason == "ACR flip (genuine pivot)"


# ---------- Consolidation (pre-commitment) ----------

class TestConsolidation:
    def test_t_rec_step_is_anchor(self):
        steps = ["Start", "Work", "Commit here", "After"]
        eat = [0.5, 0.5, 0.5, 0.5]
        acr = [None, None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=2)
        assert result[2].label == StepLabel.ANCHOR
        assert result[2].reason == "consolidation (pre-commitment)"

    def test_t_rec_none_no_consolidation(self):
        steps = ["Start", "Work", "More work"]
        eat = [0.5, 0.5, 0.5]
        acr = [None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        # Without t_rec, no consolidation step should be labeled
        reasons = _reasons(result)
        assert "consolidation (pre-commitment)" not in reasons


# ---------- Code block protection ----------

class TestCodeBlockProtection:
    def test_code_step_is_anchor(self):
        steps = ["Start", "```\nprint('hello')\n```", "Done"]
        eat = [0.5, 0.5, 0.5]
        acr = [None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        assert result[1].label == StepLabel.ANCHOR
        assert result[1].reason == "code block (protected)"


# ---------- Post-commitment noise labeling ----------

class TestPostCommitmentNoise:
    def test_low_eat_post_commit_is_noise(self):
        """After t_rec, a step with EAT strictly below the threshold should be NOISE.

        _percentile with percentile=20 on 6 values: idx = int(6*0.20) = 1.
        sorted eat = [0.001, 0.05, 0.3, 0.5, 0.9, 0.9] => threshold = 0.05.
        Post-commit step with eat=0.001 < 0.05 => NOISE.
        """
        steps = ["Start", "A", "B", "Commit", "Mid-eat step", "Low-eat filler"]
        eat = [0.9, 0.9, 0.5, 0.3, 0.05, 0.001]
        acr = [None, None, None, None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=3)
        # Step 5: eat=0.001 < threshold=0.05 => NOISE
        assert result[5].label == StepLabel.NOISE

    def test_high_eat_post_commit_not_noise(self):
        """After t_rec, a step with high EAT should be UNDECIDED, not NOISE."""
        steps = ["Start", "Commit", "Important verification"]
        eat = [0.5, 0.5, 0.9]
        acr = [None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=1)
        assert result[2].label == StepLabel.UNDECIDED

    def test_post_commit_acr_flip_not_noise(self):
        """After t_rec, a step with an ACR flip should NOT be noise even with low EAT."""
        steps = ["Start", "Commit", "Pivot step"]
        eat = [0.5, 0.5, 0.01]
        acr = ["A", "A", "B"]  # flip at index 2
        result = classify_steps(steps, eat, acr, t_rec=1)
        # ACR flip takes priority, so it becomes ANCHOR
        assert result[2].label == StepLabel.ANCHOR
        assert result[2].reason == "ACR flip (genuine pivot)"


# ---------- No t_rec (no commitment detected) ----------

class TestNoCommitment:
    def test_all_undecided_except_first(self):
        """When t_rec=None and no special patterns, only step 0 is ANCHOR."""
        steps = ["Start", "Work A", "Work B", "Work C"]
        eat = [0.5, 0.5, 0.5, 0.5]
        acr = [None, None, None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        labels = _labels(result)
        assert labels[0] == StepLabel.ANCHOR
        assert all(l == StepLabel.UNDECIDED for l in labels[1:])

    def test_no_post_commit_noise_without_t_rec(self):
        """Without t_rec, there should be no post-commit noise labeling."""
        steps = ["Start", "Work"]
        eat = [0.01, 0.01]
        acr = [None, None]
        result = classify_steps(steps, eat, acr, t_rec=None)
        labels = _labels(result)
        assert StepLabel.NOISE not in labels


# ---------- _percentile helper ----------

class TestPercentile:
    def test_empty_list(self):
        assert _percentile([], 50) == 0.0

    def test_single_value(self):
        assert _percentile([5.0], 20) == 5.0

    def test_median(self):
        result = _percentile([1.0, 2.0, 3.0, 4.0, 5.0], 50)
        # idx = int(5 * 50 / 100) = 2 => sorted[2] = 3.0
        assert result == 3.0

    def test_low_percentile(self):
        result = _percentile([10.0, 20.0, 30.0, 40.0, 50.0], 20)
        # idx = int(5 * 20 / 100) = 1 => sorted[1] = 20.0
        assert result == 20.0


# ---------- Priority ordering ----------

class TestPriorityOrdering:
    def test_plan_checked_before_acr(self):
        """Plan detection takes priority over ACR flip."""
        steps = ["Start", "Let me solve this by using substitution"]
        eat = [0.5, 0.5]
        acr = ["A", "B"]  # ACR flip at index 1
        result = classify_steps(steps, eat, acr, t_rec=None)
        # Plan detection is checked first, so reason should be plan
        assert result[1].reason == "plan generation"

    def test_acr_checked_before_t_rec(self):
        """ACR flip is checked before consolidation (t_rec)."""
        steps = ["Start", "Pivot step"]
        eat = [0.5, 0.5]
        acr = ["A", "B"]  # ACR flip at index 1
        result = classify_steps(steps, eat, acr, t_rec=1)
        # ACR flip should win over t_rec consolidation
        assert result[1].reason == "ACR flip (genuine pivot)"
