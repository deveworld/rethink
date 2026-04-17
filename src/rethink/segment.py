"""Step segmentation for reasoning traces."""

import re

TRANSITION_MARKERS = [
    # BTLA 30+ marker set (from Hammoud et al. 2025, arXiv 2504.20708)
    "Wait", "Alternatively", "Another approach", "But wait", "Hmm",
    "Let me", "So,", "Therefore", "Actually", "Hold on", "No,",
    "On second thought", "Maybe", "Instead", "Looking at this",
    "Let's", "First,", "Second,", "Third,", "Finally,",
    "However,", "In other words", "To summarize", "The answer",
    "Thus,", "Hence,", "Okay,", "Now,", "Next,", "Also,",
    "Oh,", "Ah,", "Right,",
    # Code-specific structural markers (from research finding 4.md)
    "Let me test", "Actually I need to handle", "Let me refactor",
    "Wait, this won't work", "Edge case", "Handle empty",
    "Special case", "Validate input", "Bug",
]

_MARKER_PATTERN = re.compile(
    r"(?:^|\n)(" + "|".join(re.escape(m) for m in TRANSITION_MARKERS) + r")",
    re.IGNORECASE,
)

_CODE_FENCE = re.compile(r"^```", re.MULTILINE)
_BLANK_LINE = re.compile(r"\n\s*\n")


def segment_trace(trace: str) -> list[str]:
    """Segment a reasoning trace into logical steps.

    Priority: transition markers > blank lines > sentence boundaries.
    Code fences are never split internally.
    """
    code_regions = _find_code_regions(trace)
    boundaries: set[int] = set()

    for m in _MARKER_PATTERN.finditer(trace):
        pos = m.start(1)
        if not _in_code(pos, code_regions):
            boundaries.add(pos)

    for m in _BLANK_LINE.finditer(trace):
        pos = m.end()
        if pos < len(trace) and not _in_code(pos, code_regions):
            boundaries.add(pos)

    if len(boundaries) < 3:
        for m in re.finditer(r"[.!?]\s+", trace):
            pos = m.end()
            if not _in_code(pos, code_regions):
                boundaries.add(pos)

    sorted_bounds = sorted(boundaries)
    steps: list[str] = []
    prev = 0
    for b in sorted_bounds:
        chunk = trace[prev:b].strip()
        if chunk:
            steps.append(chunk)
        prev = b
    tail = trace[prev:].strip()
    if tail:
        steps.append(tail)

    if not steps:
        return [trace.strip()] if trace.strip() else []

    return steps


def _find_code_regions(text: str) -> list[tuple[int, int]]:
    fences = list(_CODE_FENCE.finditer(text))
    regions = []
    i = 0
    while i + 1 < len(fences):
        regions.append((fences[i].start(), fences[i + 1].end()))
        i += 2
    return regions


def _in_code(pos: int, regions: list[tuple[int, int]]) -> bool:
    return any(start <= pos <= end for start, end in regions)


def is_code_step(step: str) -> bool:
    return bool(_CODE_FENCE.search(step))
