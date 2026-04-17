"""Commitment detection signals: EAT, ACR, attention."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class StepSignals:
    eat: list[float]       # entropy after </think> per step
    acr: list[str | None]  # interim answer per step (None if unparseable)
    t_rec: int | None      # commitment point index


def _build_acr_prompts(llm, question: str, steps: list[str], think_token: str = "</think>", benchmark: str = "math500") -> tuple[list[str], list[int]]:
    """Build raw prompt strings for ACR/EAT probes using the model's chat template.

    Each prompt represents the model having thought through steps 0..i and
    then closed with </think>, ready to generate the answer.

    Returns (prompts, valid_indices) — skips steps whose prompt would exceed
    the model's max context length.
    """
    from .prompts import render_reanswer_prompt

    tokenizer = llm.get_tokenizer()
    max_len = getattr(llm.llm_engine.model_config, 'max_model_len', 32768) if hasattr(llm, 'llm_engine') else 32768

    prompts = []
    valid_indices = []
    prefix = ""
    for i, step in enumerate(steps):
        prefix = prefix + "\n" + step if i > 0 else step
        prompt = render_reanswer_prompt(llm, question, prefix, benchmark=benchmark)

        # Check token length before submitting
        tok_len = len(tokenizer.encode(prompt))
        if tok_len + 128 > max_len:  # 128 tokens buffer for answer
            continue

        prompts.append(prompt)
        valid_indices.append(i)
    return prompts, valid_indices


def compute_eat_vllm(
    llm,
    question: str,
    steps: list[str],
    think_token: str = "</think>",
    top_logprobs: int = 20,
    benchmark: str = "math500",
) -> list[float]:
    """Compute Entropy-After-Think using vLLM logprobs (correct chat template).

    EAT_i = H(next-token distribution after Q + s_1..i + </think>)

    Uses the tokenizer's chat template for correct input formatting.
    Entropy is approximated from top-k logprobs (k=20, vLLM max).
    Steps whose prompt exceeds max context are assigned EAT=0.0.
    """
    from vllm import SamplingParams

    prompts, valid_indices = _build_acr_prompts(llm, question, steps, think_token, benchmark=benchmark)

    if not prompts:
        return [0.0] * len(steps)

    params = SamplingParams(
        temperature=0.0,
        max_tokens=1,
        logprobs=top_logprobs,
    )
    outputs = llm.generate(prompts, params)

    entropies = [0.0] * len(steps)
    for out, idx in zip(outputs, valid_indices):
        token_logprobs = out.outputs[0].logprobs
        if token_logprobs and len(token_logprobs) > 0:
            lp_dict = token_logprobs[0]
            log_probs = [lp.logprob for lp in lp_dict.values()]
            entropies[idx] = _entropy_from_logprobs(log_probs)

    return entropies


def _entropy_from_logprobs(log_probs: list[float]) -> float:
    """Compute entropy from top-k log probabilities.

    Approximates H(p) using the top-k tokens. The remaining probability
    mass is lumped into a single "tail" bin for a conservative estimate.
    """
    if not log_probs:
        return 0.0

    probs = [math.exp(lp) for lp in log_probs]
    total = sum(probs)
    tail_mass = max(0.0, 1.0 - total)

    entropy = 0.0
    for p in probs:
        if p > 0:
            entropy -= p * math.log2(p)

    if tail_mass > 1e-10:
        entropy -= tail_mass * math.log2(tail_mass)

    return entropy


def compute_acr(
    llm,
    question: str,
    steps: list[str],
    think_token: str = "</think>",
    max_answer_tokens: int = 128,
    benchmark: str = "math500",
) -> list[str | None]:
    """Compute Answer Convergence Ratio: forced answer at each boundary.

    Steps whose prompt exceeds max context are assigned None.
    """
    from vllm import SamplingParams

    prompts, valid_indices = _build_acr_prompts(llm, question, steps, think_token, benchmark=benchmark)

    if not prompts:
        return [None] * len(steps)

    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_answer_tokens,
        stop=["\n\n"],
    )
    outputs = llm.generate(prompts, params)

    answers: list[str | None] = [None] * len(steps)
    for out, idx in zip(outputs, valid_indices):
        text = out.outputs[0].text.strip()
        answers[idx] = _extract_boxed(text) or _extract_answer(text)

    return answers


def compute_acr_and_eat(
    llm,
    question: str,
    steps: list[str],
    think_token: str = "</think>",
    max_answer_tokens: int = 128,
    top_logprobs: int = 20,
    benchmark: str = "math500",
) -> tuple[list[str | None], list[float]]:
    """Compute ACR and EAT together in a single batched call.

    More efficient than separate calls. Returns (acr, eat).
    Steps whose prompt exceeds max context get None/0.0.
    """
    from vllm import SamplingParams

    prompts, valid_indices = _build_acr_prompts(llm, question, steps, think_token, benchmark=benchmark)

    if not prompts:
        return [None] * len(steps), [0.0] * len(steps)

    params = SamplingParams(
        temperature=0.0,
        max_tokens=max_answer_tokens,
        stop=["\n\n"],
        logprobs=top_logprobs,
    )
    outputs = llm.generate(prompts, params)

    answers: list[str | None] = [None] * len(steps)
    entropies: list[float] = [0.0] * len(steps)
    for out, idx in zip(outputs, valid_indices):
        text = out.outputs[0].text.strip()
        answers[idx] = _extract_boxed(text) or _extract_answer(text)

        token_logprobs = out.outputs[0].logprobs
        if token_logprobs and len(token_logprobs) > 0:
            lp_dict = token_logprobs[0]
            log_probs = [lp.logprob for lp in lp_dict.values()]
            entropies[idx] = _entropy_from_logprobs(log_probs)

    return answers, entropies


def detect_commitment(
    eat: list[float],
    acr: list[str | None],
    stability_window: int = 3,
) -> int | None:
    """Detect commitment point t_rec.

    t_rec = first i such that ACR is stable for >= stability_window
    consecutive boundaries AND EAT_i below median.
    When EAT is unavailable (all zeros), use ACR stability alone.
    """
    if len(acr) < stability_window:
        return None

    eat_available = any(e != 0.0 for e in eat)
    median_eat = float(np.median(eat)) if eat_available else None

    for i in range(len(acr) - stability_window + 1):
        window = acr[i : i + stability_window]
        if all(a is not None for a in window) and len(set(window)) == 1:
            if not eat_available or eat[i] < median_eat:
                return i + stability_window - 1

    return None


def compute_step_entropy(
    model,
    tokenizer,
    question: str,
    steps: list[str],
) -> list[float]:
    """Compute Step Entropy: sum of per-token Shannon entropy within each step.

    This matches the original Step Entropy paper's definition (Sec 3.1-3.2):
    step_entropy_i = sum of H(p(t_j | t_<j)) for all tokens j in step i.

    NOTE: requires HF model (not vLLM). Token position tracking is approximate
    due to BPE boundary effects.
    """
    import torch

    entropies = []
    full_text = question + "\n<think>\n" + "\n".join(steps) + "\n</think>"

    inputs = tokenizer(full_text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
    all_logits = outputs.logits[0]

    current_pos = 0
    for i, step in enumerate(steps):
        step_tokens = tokenizer(step, add_special_tokens=False).input_ids
        n_tokens = len(step_tokens)

        if i == 0:
            prefix_tokens = tokenizer(
                question + "\n<think>\n", add_special_tokens=False
            ).input_ids
            current_pos = len(prefix_tokens)
        else:
            sep_tokens = tokenizer("\n", add_special_tokens=False).input_ids
            current_pos += len(sep_tokens)

        step_entropy = 0.0
        for j in range(n_tokens):
            pos = current_pos + j
            if pos < len(all_logits):
                logits = all_logits[pos]
                probs = torch.softmax(logits, dim=-1)
                token_entropy = -torch.sum(
                    probs * torch.log2(probs + 1e-12)
                ).item()
                step_entropy += token_entropy

        entropies.append(step_entropy)
        current_pos += n_tokens

    return entropies


def _extract_boxed(text: str) -> str | None:
    r"""Extract content of the last \boxed{...}, handling nested braces."""
    idx = text.rfind(r"\boxed{")
    if idx == -1:
        return None
    start = idx + len(r"\boxed{")
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    result = text[start : pos - 1].strip()
    return result if result else None


def _extract_answer(text: str) -> str | None:
    text = text.strip()
    return text if text else None
