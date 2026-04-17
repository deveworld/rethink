"""Full denoising pipeline: generate → segment → signal → anchor → compress → reanswer."""

from dataclasses import dataclass, field

from .segment import segment_trace
from .anchors import classify_steps, LabeledStep
from .compress import compress_trace
from .reanswer import reanswer
from .signals import compute_acr, detect_commitment


@dataclass
class DenoiseResult:
    question: str
    original_trace: str
    original_answer: str
    steps: list[str] = field(default_factory=list)
    labeled_steps: list[LabeledStep] = field(default_factory=list)
    compressed_trace: str = ""
    denoised_answer: str = ""
    t_rec: int | None = None
    eat: list[float] = field(default_factory=list)
    acr: list[str | None] = field(default_factory=list)
    pass1_tokens: int = 0
    pass2_tokens: int = 0


def run_pipeline(
    llm,
    question: str,
    trace: str,
    original_answer: str,
    eat: list[float] | None = None,
    temperature: float = 0.0,
    max_retain_ratio: float = 0.6,
    stability_window: int = 3,
) -> DenoiseResult:
    """Run the full anchor-preserving denoising pipeline on a single trace."""
    result = DenoiseResult(
        question=question,
        original_trace=trace,
        original_answer=original_answer,
    )

    result.steps = segment_trace(trace)
    n = len(result.steps)

    if n <= 3:
        result.denoised_answer = original_answer
        return result

    result.acr = compute_acr(llm, question, result.steps)

    if eat is not None:
        result.eat = eat
    else:
        result.eat = [0.0] * n

    result.t_rec = detect_commitment(
        result.eat, result.acr, stability_window=stability_window,
    )

    result.labeled_steps = classify_steps(
        result.steps, result.eat, result.acr, result.t_rec,
    )

    result.compressed_trace = compress_trace(
        result.labeled_steps, max_retain_ratio=max_retain_ratio,
    )

    result.denoised_answer = reanswer(
        llm, question, result.compressed_trace, temperature=temperature,
    )

    result.pass1_tokens = len(trace.split())
    result.pass2_tokens = len(result.compressed_trace.split())

    return result
