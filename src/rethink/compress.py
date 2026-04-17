"""Trace compression: assemble denoised trace with [SKIP] placeholders."""

from .anchors import LabeledStep, StepLabel


SKIP_TOKEN = "[SKIP]"


def compress_trace(
    labeled_steps: list[LabeledStep],
    max_retain_ratio: float = 0.6,
) -> str:
    """Build compressed trace T' from labeled steps.

    - ANCHOR/UNDECIDED steps are retained.
    - Contiguous NOISE blocks are replaced by a single [SKIP].
    - If retained tokens exceed max_retain_ratio, trim UNDECIDED from the end.
    """
    total_chars = sum(len(s.text) for s in labeled_steps)
    budget = int(total_chars * max_retain_ratio)

    retained_indices = {
        s.index for s in labeled_steps if s.label != StepLabel.NOISE
    }

    retained_chars = sum(
        len(s.text) for s in labeled_steps if s.index in retained_indices
    )
    if retained_chars > budget:
        undecided = [
            s for s in reversed(labeled_steps)
            if s.label == StepLabel.UNDECIDED
        ]
        for s in undecided:
            if retained_chars <= budget:
                break
            retained_indices.discard(s.index)
            retained_chars -= len(s.text)

    parts: list[str] = []
    in_skip = False

    for s in labeled_steps:
        if s.index in retained_indices:
            in_skip = False
            parts.append(s.text)
        else:
            if not in_skip:
                parts.append(SKIP_TOKEN)
                in_skip = True

    return "\n\n".join(parts)
