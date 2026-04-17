"""Anchor classification: rule-based step labeling."""

import re
from dataclasses import dataclass
from enum import Enum

from .segment import is_code_step


class StepLabel(Enum):
    ANCHOR = "anchor"
    NOISE = "noise"
    UNDECIDED = "undecided"


@dataclass
class LabeledStep:
    index: int
    text: str
    label: StepLabel
    reason: str


PLAN_PATTERNS = [
    re.compile(r"(?:let me|i'll|i will|let's)\b.*\b(?:by|using|through|via)\b", re.I),
    re.compile(r"^(?:plan|approach|strategy|method)\s*:", re.I | re.M),
    re.compile(r"(?:first|step\s*1)\b.*(?:then|next|after that|finally)\b", re.I | re.S),
]


def classify_steps(
    steps: list[str],
    eat: list[float],
    acr: list[str | None],
    t_rec: int | None,
    eat_noise_percentile: float = 20.0,
) -> list[LabeledStep]:
    """Classify each step as ANCHOR, NOISE, or UNDECIDED."""
    n = len(steps)
    # Pad eat/acr to match steps length if shorter
    eat = list(eat) + [0.0] * max(0, n - len(eat))
    acr = list(acr) + [None] * max(0, n - len(acr))
    eat_available = any(e != 0.0 for e in eat)
    eat_threshold = _percentile(eat, eat_noise_percentile)
    labels: list[LabeledStep] = []

    for i, step in enumerate(steps):
        if i == 0:
            labels.append(LabeledStep(i, step, StepLabel.ANCHOR, "first-step framing"))
            continue

        if _is_plan_step(step):
            labels.append(LabeledStep(i, step, StepLabel.ANCHOR, "plan generation"))
            continue

        if _is_acr_flip(acr, i):
            labels.append(LabeledStep(i, step, StepLabel.ANCHOR, "ACR flip (genuine pivot)"))
            continue

        if t_rec is not None and i == t_rec:
            labels.append(LabeledStep(i, step, StepLabel.ANCHOR, "consolidation (pre-commitment)"))
            continue

        if is_code_step(step):
            labels.append(LabeledStep(i, step, StepLabel.ANCHOR, "code block (protected)"))
            continue

        if t_rec is not None and i > t_rec:
            is_low_eat = (
                (not eat_available)  # no EAT: all post-commit non-anchor = noise
                or eat[i] < eat_threshold
            )
            if is_low_eat and not _is_acr_flip(acr, i):
                labels.append(LabeledStep(i, step, StepLabel.NOISE, "post-commit low-EAT no-flip"))
                continue

        labels.append(LabeledStep(i, step, StepLabel.UNDECIDED, ""))

    return labels


def _is_plan_step(step: str) -> bool:
    return any(p.search(step) for p in PLAN_PATTERNS)


def _is_acr_flip(acr: list[str | None], i: int) -> bool:
    if i == 0 or i >= len(acr) or i - 1 >= len(acr):
        return False
    if acr[i] is None or acr[i - 1] is None:
        return False
    return acr[i] != acr[i - 1]


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    sorted_v = sorted(values)
    idx = int(len(sorted_v) * pct / 100.0)
    idx = min(idx, len(sorted_v) - 1)
    return sorted_v[idx]
