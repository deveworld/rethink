"""Tests for src/rethink/evaluate.py."""

import pytest

from rethink.evaluate import (
    normalize_answer,
    evaluate_accuracy,
    compute_repair_damage,
    extract_aime_answer,
    evaluate_aime,
    _extract_boxed,
    EvalResult,
    RepairDamage,
)


# ---------- normalize_answer ----------

class TestNormalizeAnswer:
    def test_boxed_extraction(self):
        assert normalize_answer(r"\boxed{42}") == "42"

    def test_boxed_with_surrounding_text(self):
        assert normalize_answer(r"The answer is \boxed{42} as shown") == "42"

    def test_whitespace_normalization(self):
        assert normalize_answer("  hello   world  ") == "hello world"

    def test_case_insensitive(self):
        assert normalize_answer("ABC") == "abc"

    def test_comma_removal(self):
        assert normalize_answer("1,000,000") == "1000000"

    def test_dollar_sign_removal(self):
        assert normalize_answer("$500") == "500"

    def test_combined_normalization(self):
        assert normalize_answer(r"  \boxed{$1,234}  ") == "1234"

    def test_plain_number(self):
        assert normalize_answer("42") == "42"

    def test_latex_fraction(self):
        # \frac{a}{b} is normalized to (a)/(b)
        result = normalize_answer(r"\boxed{\frac{1}{2}}")
        assert result == "(1)/(2)"

    def test_latex_nested_frac(self):
        result = normalize_answer(r"\frac{3}{4}")
        assert result == "(3)/(4)"

    def test_empty_string(self):
        assert normalize_answer("") == ""

    def test_boxed_with_spaces(self):
        assert normalize_answer(r"\boxed{  x + 1  }") == "x + 1"


# ---------- evaluate_accuracy ----------

class TestEvaluateAccuracy:
    def test_perfect_accuracy(self):
        preds = ["42", "7", "100"]
        golds = ["42", "7", "100"]
        result = evaluate_accuracy(preds, golds)
        assert result.total == 3
        assert result.correct == 3
        assert result.accuracy == 100.0

    def test_zero_accuracy(self):
        preds = ["1", "2", "3"]
        golds = ["4", "5", "6"]
        result = evaluate_accuracy(preds, golds)
        assert result.total == 3
        assert result.correct == 0
        assert result.accuracy == 0.0

    def test_partial_accuracy(self):
        preds = ["42", "wrong", "100"]
        golds = ["42", "7", "100"]
        result = evaluate_accuracy(preds, golds)
        assert result.total == 3
        assert result.correct == 2
        assert abs(result.accuracy - 66.666) < 0.1

    def test_normalization_applied(self):
        """Predictions and golds should be normalized before comparison."""
        preds = [r"\boxed{42}", "  7  ", "$100"]
        golds = ["42", "7", "100"]
        result = evaluate_accuracy(preds, golds)
        assert result.correct == 3

    def test_empty_lists(self):
        result = evaluate_accuracy([], [])
        assert result.total == 0
        assert result.correct == 0
        assert result.accuracy == 0.0

    def test_single_item(self):
        result = evaluate_accuracy(["42"], ["42"])
        assert result.total == 1
        assert result.correct == 1
        assert result.accuracy == 100.0


# ---------- compute_repair_damage ----------

class TestRepairDamage:
    def test_pure_repair(self):
        """Baseline wrong, method correct = repair."""
        baseline = ["wrong"]
        method = ["42"]
        golds = ["42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.repair == 1
        assert rd.damage == 0
        assert rd.unchanged_correct == 0
        assert rd.unchanged_wrong == 0
        assert rd.net == 1

    def test_pure_damage(self):
        """Baseline correct, method wrong = damage."""
        baseline = ["42"]
        method = ["wrong"]
        golds = ["42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.repair == 0
        assert rd.damage == 1
        assert rd.net == -1

    def test_unchanged_correct(self):
        baseline = ["42"]
        method = ["42"]
        golds = ["42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.unchanged_correct == 1
        assert rd.net == 0

    def test_unchanged_wrong(self):
        baseline = ["wrong1"]
        method = ["wrong2"]
        golds = ["42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.unchanged_wrong == 1
        assert rd.net == 0

    def test_mixed_scenario(self):
        baseline = ["wrong", "42", "42", "wrong"]
        method = ["42", "wrong", "42", "wrong2"]
        golds = ["42", "42", "42", "42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.repair == 1       # idx 0: wrong->right
        assert rd.damage == 1       # idx 1: right->wrong
        assert rd.unchanged_correct == 1  # idx 2: right->right
        assert rd.unchanged_wrong == 1    # idx 3: wrong->wrong
        assert rd.net == 0

    def test_ratio_no_damage(self):
        """Ratio should be repair/max(damage,1) to avoid div-by-zero."""
        rd = RepairDamage(repair=5, damage=0)
        assert rd.ratio == 5.0

    def test_ratio_with_damage(self):
        rd = RepairDamage(repair=6, damage=3)
        assert rd.ratio == 2.0

    def test_empty_lists(self):
        rd = compute_repair_damage([], [], [])
        assert rd.repair == 0
        assert rd.damage == 0
        assert rd.net == 0

    def test_normalization_in_comparison(self):
        """Repair/damage should use normalized answers."""
        baseline = [r"\boxed{wrong}"]
        method = [r"\boxed{42}"]
        golds = ["42"]
        rd = compute_repair_damage(baseline, method, golds)
        assert rd.repair == 1


# ---------- _extract_boxed ----------

class TestExtractBoxed:
    def test_simple_boxed(self):
        assert _extract_boxed(r"\boxed{42}") == "42"

    def test_nested_braces(self):
        assert _extract_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"

    def test_no_boxed(self):
        assert _extract_boxed("just text") == "just text"

    def test_multiple_boxed_uses_last(self):
        text = r"First \boxed{1} then \boxed{2}"
        assert _extract_boxed(text) == "2"

    def test_deeply_nested(self):
        text = r"\boxed{a{b{c}}}"
        assert _extract_boxed(text) == "a{b{c}}"


# ---------- extract_aime_answer ----------

class TestExtractAimeAnswer:
    def test_boxed_integer(self):
        assert extract_aime_answer(r"The answer is \boxed{42}") == "42"

    def test_multiple_boxed_picks_last(self):
        assert extract_aime_answer(r"\boxed{10} ... \boxed{99}") == "99"

    def test_fallback_to_last_integer(self):
        assert extract_aime_answer("I think the answer is 7") == "7"

    def test_no_integer(self):
        assert extract_aime_answer("no numbers here") == ""

    def test_large_numbers_not_aime(self):
        # AIME answers are 0-999; the regex looks for \b(\d{1,3})\b
        assert extract_aime_answer("The value is 1234 but also 5") == "5"

    def test_boxed_non_integer_skipped(self):
        # \boxed{abc} does not match \boxed\{(\d+)\}, falls back to integer scan
        assert extract_aime_answer(r"\boxed{abc} ... 42") == "42"


# ---------- evaluate_aime ----------

class TestEvaluateAime:
    def test_perfect(self):
        preds = [r"\boxed{42}", r"\boxed{7}"]
        golds = ["42", "7"]
        result = evaluate_aime(preds, golds)
        assert result.correct == 2
        assert result.accuracy == 100.0

    def test_wrong(self):
        preds = [r"\boxed{1}"]
        golds = ["2"]
        result = evaluate_aime(preds, golds)
        assert result.correct == 0

    def test_empty(self):
        result = evaluate_aime([], [])
        assert result.total == 0
        assert result.accuracy == 0.0


# ---------- normalize_answer: additional LaTeX handling ----------

class TestNormalizeAnswerLatex:
    def test_text_command_stripped(self):
        result = normalize_answer(r"\text{hello}")
        assert result == "hello"

    def test_mathrm_stripped(self):
        result = normalize_answer(r"\mathrm{cm}")
        assert result == "cm"

    def test_left_right_stripped(self):
        result = normalize_answer(r"\left(\right)")
        assert result == "()"

    def test_brace_whitespace_collapsed(self):
        result = normalize_answer(r"\frac{ 1 }{ 2 }")
        assert result == "(1)/(2)"
