"""Evaluation: accuracy, repair/damage decomposition, metrics."""

import re
from dataclasses import dataclass


@dataclass
class EvalResult:
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0


@dataclass
class RepairDamage:
    repair: int = 0         # wrong→right
    damage: int = 0         # right→wrong
    unchanged_correct: int = 0
    unchanged_wrong: int = 0
    net: int = 0            # repair - damage

    @property
    def ratio(self) -> float:
        return self.repair / max(self.damage, 1)


def evaluate_accuracy(predictions: list[str], golds: list[str]) -> EvalResult:
    if len(predictions) != len(golds):
        raise ValueError(
            f"predictions length ({len(predictions)}) != golds length ({len(golds)})"
        )
    correct = sum(
        1 for p, g in zip(predictions, golds)
        if normalize_answer(p) == normalize_answer(g)
    )
    return EvalResult(
        total=len(golds),
        correct=correct,
        accuracy=correct / max(len(golds), 1) * 100,
    )


def compute_repair_damage(
    baseline_preds: list[str],
    method_preds: list[str],
    golds: list[str],
) -> RepairDamage:
    rd = RepairDamage()
    for bp, mp, g in zip(baseline_preds, method_preds, golds):
        g_norm = normalize_answer(g)
        b_correct = normalize_answer(bp) == g_norm
        m_correct = normalize_answer(mp) == g_norm

        if not b_correct and m_correct:
            rd.repair += 1
        elif b_correct and not m_correct:
            rd.damage += 1
        elif b_correct and m_correct:
            rd.unchanged_correct += 1
        else:
            rd.unchanged_wrong += 1

    rd.net = rd.repair - rd.damage
    return rd


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison, including LaTeX expressions."""
    answer = answer.strip()

    # Extract innermost \boxed{...} (handles nesting)
    answer = _extract_boxed(answer)

    # Strip \text{...} and \mathrm{...} → contents
    answer = re.sub(r"\\text\s*\{([^}]*)\}", r"\1", answer)
    answer = re.sub(r"\\mathrm\s*\{([^}]*)\}", r"\1", answer)

    # Strip \left and \right delimiters
    answer = re.sub(r"\\left\s*([(\[{|.])", r"\1", answer)
    answer = re.sub(r"\\right\s*([)\]}|.])", r"\1", answer)

    # Strip whitespace inside braces: { a } → {a}  (before \frac conversion)
    answer = re.sub(r"\{\s+", "{", answer)
    answer = re.sub(r"\s+\}", "}", answer)

    # Normalize \frac{a}{b} → (a)/(b)
    while r"\frac" in answer:
        prev = answer
        answer = re.sub(
            r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}",
            r"(\1)/(\2)",
            answer,
        )
        if answer == prev:
            break

    # Strip remaining common LaTeX commands (preserve semantic math functions)
    answer = re.sub(r"\\(pi|infty|sqrt|alpha|beta|gamma|theta|phi|omega|cos|sin|tan|log|ln)", r"\1", answer)
    answer = re.sub(r"\\(?:cdot|times)", "*", answer)
    answer = re.sub(r"\\(?:div)", "/", answer)
    answer = re.sub(r"\\[a-zA-Z]+", "", answer)

    answer = answer.strip().lower()
    answer = re.sub(r"\s+", " ", answer)
    answer = re.sub(r"[,$]", "", answer)
    return answer


def _extract_boxed(text: str) -> str:
    r"""Extract the content of the innermost \boxed{...}, handling nesting."""
    # Find the last \boxed (often the final answer)
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return text
    # Walk forward counting braces
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    return text[start : pos - 1]


# ---------------------------------------------------------------------------
# AIME-specific integer extractor
# ---------------------------------------------------------------------------

def extract_aime_answer(response: str) -> str:
    """Extract the AIME answer (an integer 0-999) from model output.

    Looks for the last integer that appears in the response, since the
    final number is typically the answer.  Falls back to "" if nothing found.
    """
    # Try boxed first
    boxed = re.findall(r"\\boxed\{(\d+)\}", response)
    if boxed:
        return boxed[-1]
    # Fallback: last integer token in the text
    ints = re.findall(r"\b(\d{1,3})\b", response)
    if ints:
        return ints[-1]
    return ""


def evaluate_aime(predictions: list[str], golds: list[str]) -> EvalResult:
    """Evaluate AIME predictions using integer extraction."""
    correct = 0
    for pred, gold in zip(predictions, golds):
        pred_ans = extract_aime_answer(pred).strip()
        gold_ans = gold.strip()
        if pred_ans == gold_ans:
            correct += 1
    return EvalResult(
        total=len(golds),
        correct=correct,
        accuracy=correct / max(len(golds), 1) * 100,
    )


# ---------------------------------------------------------------------------
# HumanEval evaluation (delegates to eval_code module)
# ---------------------------------------------------------------------------

def evaluate_humaneval(
    predictions: list[str],
    problems: list[dict],
    timeout: float = 5.0,
) -> EvalResult:
    """Evaluate HumanEval predictions via code execution.

    *predictions* are model-generated function bodies.
    *problems* are the original dataset rows (must contain 'prompt',
    'test', and 'entry_point' keys).
    """
    from rethink.eval_code import run_humaneval_test  # lazy import

    correct = 0
    for pred, prob in zip(predictions, problems):
        passed = run_humaneval_test(
            generated_code=pred,
            prompt=prob["prompt"],
            test_code=prob["test"],
            entry_point=prob["entry_point"],
            timeout=timeout,
        )
        if passed:
            correct += 1
    return EvalResult(
        total=len(problems),
        correct=correct,
        accuracy=correct / max(len(problems), 1) * 100,
    )
