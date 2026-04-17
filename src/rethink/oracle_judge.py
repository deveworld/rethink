"""C1a oracle annotation: LLM-as-judge for trace step classification.

Uses Anthropic Claude (Sonnet 4.6) to label each reasoning step as
ESSENTIAL, NOISE, or AMBIGUOUS.  Runs 5 independent judgments at
temperature 0.2-0.4 and applies asymmetric aggregation:
  - NOISE  requires 4/5 agreement  (high precision: avoid removing useful steps)
  - ESSENTIAL requires 3/5 agreement  (recover anchors aggressively)
  - Otherwise AMBIGUOUS

Protocol follows research_plan_v0.3.md section 2.8 / C1a.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6-20250514"
TEMPERATURES = [0.2, 0.25, 0.3, 0.35, 0.4]
NUM_RUNS = 5
MAX_TOKENS = 8192

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


class OracleLabel(Enum):
    ESSENTIAL = "ESSENTIAL"
    NOISE = "NOISE"
    AMBIGUOUS = "AMBIGUOUS"


@dataclass
class StepJudgment:
    """Single-run judgment for one step."""
    step_index: int
    label: OracleLabel
    confidence: float
    rationale: str
    depends_on: list[int] = field(default_factory=list)


@dataclass
class AggregatedStep:
    """Aggregated judgment for one step after multi-run voting."""
    step_index: int
    text: str
    label: OracleLabel
    confidence: float
    rationale: str
    depends_on: list[int] = field(default_factory=list)
    vote_counts: dict[str, int] = field(default_factory=dict)


@dataclass
class NoiseSpan:
    """A contiguous span of steps all labeled NOISE."""
    start: int  # inclusive
    end: int    # inclusive


@dataclass
class JudgeResult:
    """Complete oracle annotation for one trace."""
    per_step: list[AggregatedStep]
    contiguous_noise_spans: list[NoiseSpan]
    overall_confidence: float
    essential_count: int = 0
    noise_count: int = 0
    ambiguous_count: int = 0
    noise_fraction: float = 0.0


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a rigorous reasoning-trace annotator for a research project on \
chain-of-thought denoising.  Your task is to judge whether each numbered \
step in a model's reasoning trace is ESSENTIAL, NOISE, or AMBIGUOUS for \
arriving at the correct (gold) answer.

Apply the following rubric exactly:

ESSENTIAL — Removing this step would materially reduce the ability to \
derive the gold answer.  Examples: problem restatement that extracts key \
constraints, genuine plan generation, a correct algebraic manipulation on \
the critical path, a pivotal insight or course-correction that redirects \
reasoning toward the gold answer, the step that first produces the gold \
answer or a necessary intermediate result.

NOISE — The step is filler, repetition, an unsupported guess, a dead-end \
that is never reused, redundant post-solution checking that adds no new \
information, structural looping ("Wait, let me reconsider..." that \
returns to the same conclusion), or performative narration after the \
answer has already been established.  A step is NOISE only if every \
downstream step that matters can be reached without it.

AMBIGUOUS — You are genuinely uncertain whether the step is essential or \
noise.  Use this sparingly: only when the step's contribution is unclear \
even after careful analysis.

Additional guidelines:
- Consider dependency: if step j relies on a result first computed in \
step i, step i is ESSENTIAL regardless of other properties.
- A step that re-derives an already-established result is NOISE unless \
it corrects an error.
- Post-solution verification that merely confirms an already-correct \
answer without adding new insight is NOISE.
- A dead-end exploration is NOISE only if no later step references or \
builds on its result.
- When in doubt between ESSENTIAL and NOISE, label AMBIGUOUS.
- Report dependency indices: for each step, list which earlier steps it \
materially depends on (empty list if none)."""

USER_PROMPT_TEMPLATE = """\
## Question

{question}

## Gold answer

{gold_answer}

## Reasoning trace (numbered steps)

{numbered_steps}

## Instructions

For each step, output a JSON object with these fields:
- "step_index": integer (0-based)
- "label": one of "ESSENTIAL", "NOISE", "AMBIGUOUS"
- "confidence": float 0.0-1.0 (your confidence in this label)
- "rationale": one sentence explaining your judgment
- "depends_on": list of integer step indices this step depends on

Return a JSON object with a single key "steps" containing an array of \
these objects, one per step.  Return ONLY the JSON, no other text.

Example format:
```json
{{"steps": [{{"step_index": 0, "label": "ESSENTIAL", "confidence": 0.95, "rationale": "First step frames the problem correctly.", "depends_on": []}}]}}
```"""


def _format_numbered_steps(steps: list[str]) -> str:
    """Format steps with 0-based numbering for the prompt."""
    parts = []
    for i, step in enumerate(steps):
        # Truncate very long steps to keep prompt manageable
        text = step if len(step) <= 2000 else step[:1997] + "..."
        parts.append(f"[Step {i}]\n{text}")
    return "\n\n".join(parts)


def _build_user_prompt(
    question: str, trace_steps: list[str], gold_answer: str
) -> str:
    numbered = _format_numbered_steps(trace_steps)
    return USER_PROMPT_TEMPLATE.format(
        question=question,
        gold_answer=gold_answer,
        numbered_steps=numbered,
    )


# ---------------------------------------------------------------------------
# Response parsing
# ---------------------------------------------------------------------------

def _parse_response(text: str, n_steps: int) -> list[StepJudgment]:
    """Parse a single Sonnet response into per-step judgments."""
    # Strip markdown code fences if present
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        # Try to find JSON object in the response
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                logger.warning("Failed to parse judge response as JSON")
                return _fallback_judgments(n_steps)
        else:
            logger.warning("No JSON found in judge response")
            return _fallback_judgments(n_steps)

    steps_data = data.get("steps", [])
    if not steps_data:
        logger.warning("Empty 'steps' array in judge response")
        return _fallback_judgments(n_steps)

    judgments: list[StepJudgment] = []
    seen_indices: set[int] = set()

    for item in steps_data:
        idx = item.get("step_index", -1)
        if not (0 <= idx < n_steps):
            continue
        if idx in seen_indices:
            continue
        seen_indices.add(idx)

        label_str = item.get("label", "AMBIGUOUS").upper()
        try:
            label = OracleLabel(label_str)
        except ValueError:
            label = OracleLabel.AMBIGUOUS

        confidence = float(item.get("confidence", 0.5))
        confidence = max(0.0, min(1.0, confidence))

        rationale = str(item.get("rationale", ""))
        depends_on = item.get("depends_on", [])
        if not isinstance(depends_on, list):
            depends_on = []
        depends_on = [d for d in depends_on if isinstance(d, int) and 0 <= d < n_steps]

        judgments.append(StepJudgment(
            step_index=idx,
            label=label,
            confidence=confidence,
            rationale=rationale,
            depends_on=depends_on,
        ))

    # Fill in any missing steps as AMBIGUOUS
    for i in range(n_steps):
        if i not in seen_indices:
            judgments.append(StepJudgment(
                step_index=i,
                label=OracleLabel.AMBIGUOUS,
                confidence=0.0,
                rationale="(missing from judge response)",
            ))

    judgments.sort(key=lambda j: j.step_index)
    return judgments


def _fallback_judgments(n_steps: int) -> list[StepJudgment]:
    """Return all-AMBIGUOUS when parsing fails."""
    return [
        StepJudgment(
            step_index=i,
            label=OracleLabel.AMBIGUOUS,
            confidence=0.0,
            rationale="(parse failure — defaulting to AMBIGUOUS)",
        )
        for i in range(n_steps)
    ]


# ---------------------------------------------------------------------------
# Single-run call
# ---------------------------------------------------------------------------

async def _call_judge_once(
    client: anthropic.AsyncAnthropic,
    question: str,
    trace_steps: list[str],
    gold_answer: str,
    temperature: float,
) -> list[StepJudgment]:
    """Run a single Sonnet judgment call."""
    user_prompt = _build_user_prompt(question, trace_steps, gold_answer)

    response = await client.messages.create(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        temperature=temperature,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_prompt}],
    )

    text = response.content[0].text
    return _parse_response(text, len(trace_steps))


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _aggregate_judgments(
    all_runs: list[list[StepJudgment]],
    trace_steps: list[str],
) -> list[AggregatedStep]:
    """Asymmetric aggregation across runs.

    NOISE  requires 4/5 agreement  (high-precision: avoid removing useful steps).
    ESSENTIAL requires 3/5 agreement (recover anchors aggressively).
    Otherwise AMBIGUOUS.
    """
    n_steps = len(trace_steps)
    n_runs = len(all_runs)
    aggregated: list[AggregatedStep] = []

    for step_idx in range(n_steps):
        votes: dict[str, int] = {"ESSENTIAL": 0, "NOISE": 0, "AMBIGUOUS": 0}
        confidences: list[float] = []
        rationales: list[str] = []
        all_deps: list[list[int]] = []

        for run in all_runs:
            # Find this step in the run
            judgment = next(
                (j for j in run if j.step_index == step_idx), None
            )
            if judgment is None:
                votes["AMBIGUOUS"] += 1
                confidences.append(0.0)
                continue
            votes[judgment.label.value] += 1
            confidences.append(judgment.confidence)
            rationales.append(judgment.rationale)
            all_deps.append(judgment.depends_on)

        # Asymmetric thresholds
        noise_threshold = max(4, int(n_runs * 0.8))   # 4/5
        essential_threshold = max(3, int(n_runs * 0.6))  # 3/5

        if votes["NOISE"] >= noise_threshold:
            final_label = OracleLabel.NOISE
        elif votes["ESSENTIAL"] >= essential_threshold:
            final_label = OracleLabel.ESSENTIAL
        else:
            final_label = OracleLabel.AMBIGUOUS

        # Confidence: mean confidence of runs that voted for the winning label
        winning_confidences = []
        for run in all_runs:
            j = next((j for j in run if j.step_index == step_idx), None)
            if j and j.label == final_label:
                winning_confidences.append(j.confidence)
        avg_confidence = (
            sum(winning_confidences) / len(winning_confidences)
            if winning_confidences
            else sum(confidences) / max(len(confidences), 1)
        )

        # Pick rationale from majority with highest confidence
        best_rationale = ""
        best_conf = -1.0
        for run in all_runs:
            j = next((j for j in run if j.step_index == step_idx), None)
            if j and j.label == final_label and j.confidence > best_conf:
                best_conf = j.confidence
                best_rationale = j.rationale

        # Union of dependency indices across all runs
        dep_union: set[int] = set()
        for deps in all_deps:
            dep_union.update(deps)

        aggregated.append(AggregatedStep(
            step_index=step_idx,
            text=trace_steps[step_idx],
            label=final_label,
            confidence=round(avg_confidence, 3),
            rationale=best_rationale,
            depends_on=sorted(dep_union),
            vote_counts=votes,
        ))

    return aggregated


def _find_noise_spans(per_step: list[AggregatedStep]) -> list[NoiseSpan]:
    """Identify contiguous spans of NOISE steps."""
    spans: list[NoiseSpan] = []
    span_start: int | None = None

    for step in per_step:
        if step.label == OracleLabel.NOISE:
            if span_start is None:
                span_start = step.step_index
        else:
            if span_start is not None:
                spans.append(NoiseSpan(start=span_start, end=step.step_index - 1))
                span_start = None

    # Close final span
    if span_start is not None and per_step:
        spans.append(NoiseSpan(start=span_start, end=per_step[-1].step_index))

    return spans


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

async def judge_trace(
    question: str,
    trace_steps: list[str],
    gold_answer: str,
    client: anthropic.AsyncAnthropic,
) -> JudgeResult:
    """Run the C1a oracle annotation on a single trace.

    Calls Sonnet 4.6 five times at temperatures 0.2-0.4 and aggregates
    using asymmetric voting (NOISE at 4/5, ESSENTIAL at 3/5).

    Args:
        question: The problem/question text.
        trace_steps: Pre-segmented reasoning steps (use segment.segment_trace).
        gold_answer: The known correct answer.
        client: An anthropic.AsyncAnthropic instance.

    Returns:
        JudgeResult with per-step labels, noise spans, and overall confidence.
    """
    if not trace_steps:
        return JudgeResult(
            per_step=[],
            contiguous_noise_spans=[],
            overall_confidence=1.0,
        )

    # Launch 5 concurrent judge calls at different temperatures
    tasks = [
        _call_judge_once(client, question, trace_steps, gold_answer, temp)
        for temp in TEMPERATURES[:NUM_RUNS]
    ]
    all_runs = await asyncio.gather(*tasks, return_exceptions=True)

    # Filter out failed runs, fall back to AMBIGUOUS for those
    valid_runs: list[list[StepJudgment]] = []
    for run in all_runs:
        if isinstance(run, Exception):
            logger.warning("Judge run failed: %s", run)
            valid_runs.append(_fallback_judgments(len(trace_steps)))
        else:
            valid_runs.append(run)

    per_step = _aggregate_judgments(valid_runs, trace_steps)
    noise_spans = _find_noise_spans(per_step)

    essential_count = sum(1 for s in per_step if s.label == OracleLabel.ESSENTIAL)
    noise_count = sum(1 for s in per_step if s.label == OracleLabel.NOISE)
    ambiguous_count = sum(1 for s in per_step if s.label == OracleLabel.AMBIGUOUS)
    n = len(per_step)

    overall_confidence = (
        sum(s.confidence for s in per_step) / n if n > 0 else 0.0
    )

    return JudgeResult(
        per_step=per_step,
        contiguous_noise_spans=noise_spans,
        overall_confidence=round(overall_confidence, 3),
        essential_count=essential_count,
        noise_count=noise_count,
        ambiguous_count=ambiguous_count,
        noise_fraction=round(noise_count / n, 3) if n > 0 else 0.0,
    )


async def judge_traces_batch(
    traces: list[dict[str, Any]],
    client: anthropic.AsyncAnthropic,
    max_concurrent: int = 5,
) -> list[JudgeResult]:
    """Judge multiple traces with bounded concurrency.

    Args:
        traces: List of dicts, each with keys:
            - "question": str
            - "trace_steps": list[str]
            - "gold_answer": str
        client: An anthropic.AsyncAnthropic instance.
        max_concurrent: Maximum number of traces to judge in parallel.
            Each trace internally runs 5 Sonnet calls, so effective
            API concurrency is up to max_concurrent * 5.

    Returns:
        List of JudgeResult, one per input trace, in the same order.
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _limited(trace: dict[str, Any]) -> JudgeResult:
        async with semaphore:
            return await judge_trace(
                question=trace["question"],
                trace_steps=trace["trace_steps"],
                gold_answer=trace["gold_answer"],
                client=client,
            )

    results = await asyncio.gather(
        *[_limited(t) for t in traces],
        return_exceptions=True,
    )

    final: list[JudgeResult] = []
    for i, r in enumerate(results):
        if isinstance(r, Exception):
            logger.error("Batch trace %d failed: %s", i, r)
            # Return empty result for failed traces
            final.append(JudgeResult(
                per_step=[],
                contiguous_noise_spans=[],
                overall_confidence=0.0,
            ))
        else:
            final.append(r)

    return final
