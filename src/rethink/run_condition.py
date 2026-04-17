"""Run a single experimental condition on saved C0 traces."""

import json
import random
import re
from collections import Counter
from pathlib import Path

from vllm import LLM, SamplingParams

from .anchors import classify_steps, StepLabel, LabeledStep
from .compress import compress_trace, SKIP_TOKEN
from .conditions import Condition, ConditionConfig
from .evaluate import (
    evaluate_accuracy,
    evaluate_aime,
    evaluate_humaneval,
    compute_repair_damage,
    normalize_answer,
)
from .reanswer import reanswer
from .segment import segment_trace
from .signals import compute_acr, detect_commitment


def load_precomputed_signals(signals_dir: Path, trace_id: str) -> dict | None:
    """Load pre-computed signals for a trace, if available.

    Returns a dict with keys: steps, eat, acr, t_rec, n_steps -- or None.
    """
    sig_path = signals_dir / f"{trace_id}.json"
    if not sig_path.exists():
        return None
    with open(sig_path) as f:
        return json.load(f)


def run_condition(
    llm: LLM,
    condition: Condition,
    config: ConditionConfig,
    traces_dir: Path,
    output_dir: Path,
    benchmark: str,
    problems: list[dict] | None = None,
    signals_dir: Path | None = None,
) -> dict:
    """Run a condition on all saved C0 traces and return aggregated results.

    *problems* is the original list of problem dicts (from data loaders).
    Required for HumanEval evaluation (needs ``prompt``, ``test``,
    ``entry_point`` keys).  For other benchmarks it may be ``None``.

    If *signals_dir* is provided, pre-computed signals (steps, EAT, ACR,
    t_rec) are loaded from that directory instead of being recomputed.
    """
    random.seed(42)

    output_dir.mkdir(parents=True, exist_ok=True)
    trace_files = sorted(traces_dir.glob("*.json"))

    # Build a lookup from problem id -> problem dict for HumanEval
    problem_by_id: dict[str, dict] = {}
    if problems is not None:
        for p in problems:
            problem_by_id[p["id"]] = p

    # --- Phase 1: Load traces + compute CPU work (segment/classify/compress) ---
    all_trace_data = []
    cached_results = []
    for tf in trace_files:
        out_path = output_dir / tf.name
        if out_path.exists():
            with open(out_path) as f:
                result = json.load(f)
            cached_results.append(result)
            all_trace_data.append(None)  # placeholder
            continue

        with open(tf) as f:
            trace_data = json.load(f)

        if signals_dir is not None:
            precomputed = load_precomputed_signals(signals_dir, trace_data["id"])
            if precomputed is not None:
                trace_data["_signals"] = precomputed

        all_trace_data.append(trace_data)
        cached_results.append(None)

    # --- Phase 2: Run handler with batched reanswer ---
    handler = _HANDLERS.get(condition)
    if handler is None:
        raise ValueError(f"No handler for condition {condition}")

    # Separate into: traces needing GPU work vs already cached
    pending_indices = [i for i, td in enumerate(all_trace_data) if td is not None]
    pending_traces = [all_trace_data[i] for i in pending_indices]

    if pending_traces:
        pending_results = _run_batched(
            llm, condition, config, handler, pending_traces, benchmark,
        )
    else:
        pending_results = []

    # --- Phase 3: Merge and save ---
    results = list(cached_results)
    pi = 0
    for i in pending_indices:
        result = pending_results[pi]
        result["benchmark"] = benchmark
        result["condition"] = condition.value
        results[i] = result

        out_path = output_dir / trace_files[i].name
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        pi += 1

    results = [r for r in results if r is not None]

    golds = [r["gold"] for r in results if r.get("gold")]
    baseline_preds = [r["original_answer"] for r in results if r.get("gold")]
    method_preds = [r["denoised_answer"] for r in results if r.get("gold")]

    acc = _evaluate_for_benchmark(benchmark, method_preds, golds, results, problem_by_id)
    baseline_acc = _evaluate_for_benchmark(
        benchmark, baseline_preds, golds, results, problem_by_id,
    )
    rd = compute_repair_damage(baseline_preds, method_preds, golds)

    summary = {
        "condition": condition.value,
        "benchmark": benchmark,
        "n": acc.total,
        "accuracy": acc.accuracy,
        "baseline_accuracy": baseline_acc.accuracy,
        "gain": acc.accuracy - baseline_acc.accuracy,
        "repair": rd.repair,
        "damage": rd.damage,
        "net": rd.net,
        "ratio": rd.ratio,
    }

    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


def _evaluate_for_benchmark(
    benchmark: str,
    predictions: list[str],
    golds: list[str],
    results: list[dict],
    problem_by_id: dict[str, dict],
):
    """Dispatch to the correct evaluator for *benchmark*."""
    if benchmark == "aime24":
        return evaluate_aime(predictions, golds)

    if benchmark == "humaneval":
        from .generate import extract_python_code
        predictions = [extract_python_code(p) for p in predictions]
        problems_ordered = []
        for r in results:
            if r.get("gold"):
                prob = problem_by_id.get(r["id"])
                if prob is not None:
                    problems_ordered.append(prob)
                else:
                    problems_ordered.append({
                        "prompt": r.get("prompt", ""),
                        "test": r.get("test", ""),
                        "entry_point": r.get("entry_point", ""),
                    })
        return evaluate_humaneval(predictions, problems_ordered)

    return evaluate_accuracy(predictions, golds)


# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------

def _get_signals(llm, config, question, trace, trace_data, benchmark="math500"):
    """Return (steps, eat, acr, t_rec), using pre-computed signals if present.

    When no pre-computed signals exist, computes ACR+EAT together using
    vLLM logprobs (correct chat template). Falls back to ACR-only if
    logprobs are unavailable.
    """
    sig = trace_data.get("_signals")
    if sig is not None:
        return sig["steps"], sig["eat"], sig["acr"], sig["t_rec"]
    steps = segment_trace(trace)
    if len(steps) <= 3:
        return steps, [0.0] * len(steps), [None] * len(steps), None
    try:
        from .signals import compute_acr_and_eat
        acr, eat = compute_acr_and_eat(llm, question, steps, benchmark=benchmark)
    except Exception:
        acr = compute_acr(llm, question, steps, benchmark=benchmark)
        eat = [0.0] * len(steps)
    t_rec = detect_commitment(eat, acr, stability_window=config.stability_window)
    return steps, eat, acr, t_rec


# ---------------------------------------------------------------------------
# Batched execution
# ---------------------------------------------------------------------------

# Conditions that use a simple reanswer pattern (can be batched easily).
# Each handler computes a compressed trace, then calls reanswer().
_REANSWER_CONDITIONS = {
    Condition.C3_COMMITMENT_CUT,
    Condition.C4_ANCHOR_PRESERVE,
    Condition.C4A_GREEDY,
    Condition.C4B_NONGREEDY,
    Condition.C6_RANDOM_PRUNE,
    Condition.C7_STEP_ENTROPY,
    Condition.C7_EXTRACT,
    Condition.C7_SCAFFOLD,
    Condition.C7_SCAFFOLD_LONG,
    Condition.C11_NO_PLACEHOLDER,
    Condition.C12_NO_ANCHOR,
}


def _run_batched(
    llm: LLM,
    condition: Condition,
    config: ConditionConfig,
    handler,
    trace_data_list: list[dict],
    benchmark: str,
) -> list[dict]:
    """Run a condition on multiple traces with batched GPU calls."""
    if condition in _REANSWER_CONDITIONS:
        return _run_reanswer_batched(llm, condition, config, trace_data_list, benchmark)

    if condition == Condition.C9_SC2:
        return _run_sc2_batched(llm, config, trace_data_list, benchmark)

    if condition in (Condition.C13_BTLA, Condition.C14_OURS_BTLA):
        return _run_btla_batched(llm, condition, config, trace_data_list, benchmark)

    # Fallback: sequential for C0, C8
    results = []
    for td in trace_data_list:
        result = _run_single(llm, condition, config, handler, td, benchmark)
        results.append(result)
    return results


def _run_sc2_batched(
    llm: LLM,
    config: ConditionConfig,
    trace_data_list: list[dict],
    benchmark: str,
) -> list[dict]:
    """Batched SC@2: generate all second traces in one llm.chat() call."""
    from .prompts import format_prompt

    messages_list = [
        format_prompt(td["prompt"], benchmark) for td in trace_data_list
    ]

    print(f"  SC@2: batching {len(messages_list)} independent generations...")
    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)
    outputs = llm.chat(messages_list, params)

    results = []
    for td, out in zip(trace_data_list, outputs):
        second_text = out.outputs[0].text
        m = re.search(r"</think>(.*)", second_text, re.DOTALL)
        second_answer = m.group(1).strip() if m else second_text.strip()

        # Extract second trace for fair length comparison
        m2 = re.search(r"</think>", second_text)
        second_trace = second_text[:m2.start()].strip() if m2 else second_text

        original_answer = td["answer"]
        trace = td["trace"]

        a0 = normalize_answer(original_answer)
        a1 = normalize_answer(second_answer)

        if a0 == a1:
            denoised = original_answer
        elif len(second_trace) < len(trace):
            denoised = second_answer
        else:
            denoised = original_answer

        results.append({
            "id": td["id"],
            "gold": td.get("gold"),
            "original_answer": original_answer,
            "denoised_answer": denoised,
        })

    return results


def _run_reanswer_batched(
    llm: LLM,
    condition: Condition,
    config: ConditionConfig,
    trace_data_list: list[dict],
    benchmark: str,
) -> list[dict]:
    """Batch reanswer for simple denoise-and-reanswer conditions."""
    from .reanswer import reanswer_batch

    handler = _HANDLERS[condition]
    questions = []
    compressed_traces = []
    results_meta = []
    skip_indices = []  # traces that don't need reanswer (e.g. no commitment)

    for i, td in enumerate(trace_data_list):
        question = td["prompt"]
        trace = td["trace"]
        original_answer = td["answer"]

        # Compute compressed trace via handler's CPU logic
        compressed = _get_compressed_trace(
            llm, condition, config, question, trace, td, benchmark,
        )

        results_meta.append({
            "id": td["id"],
            "gold": td.get("gold"),
            "original_answer": original_answer,
        })

        if compressed is None:
            # Handler decided no reanswer needed (e.g. no commitment, short trace)
            skip_indices.append(i)
            results_meta[-1]["denoised_answer"] = original_answer
        else:
            questions.append(question)
            compressed_traces.append(compressed)

    # Batch reanswer for all non-skipped traces
    if questions:
        print(f"  Batching {len(questions)} reanswer prompts...")
        answers = reanswer_batch(
            llm, questions, compressed_traces,
            temperature=config.temperature,
            max_tokens=config.reanswer_max_tokens,
            benchmark=benchmark,
        )

        # Map answers back (empty string = overflow, fallback to original)
        ans_idx = 0
        for i, meta in enumerate(results_meta):
            if i not in skip_indices:
                ans = answers[ans_idx]
                meta["denoised_answer"] = ans if ans else meta["original_answer"]
                ans_idx += 1
    else:
        print("  No traces need reanswer (all skipped)")

    return results_meta


def _get_compressed_trace(
    llm, condition, config, question, trace, trace_data, benchmark,
) -> str | None:
    """Compute compressed trace for a single problem (CPU-only except signals).

    Returns the compressed trace string, or None if no reanswer is needed.
    """
    if condition == Condition.C3_COMMITMENT_CUT:
        steps, eat, acr, t_rec = _get_signals(llm, config, question, trace, trace_data, benchmark)
        if len(steps) <= 3 or t_rec is None:
            return None
        return "\n\n".join(steps[:t_rec + 1])

    if condition in (Condition.C4_ANCHOR_PRESERVE, Condition.C4A_GREEDY, Condition.C4B_NONGREEDY):
        steps, eat, acr, t_rec = _get_signals(llm, config, question, trace, trace_data, benchmark)
        if len(steps) <= 3:
            return None
        labeled = classify_steps(steps, eat, acr, t_rec)
        return compress_trace(labeled, max_retain_ratio=config.max_retain_ratio)

    if condition == Condition.C6_RANDOM_PRUNE:
        steps = segment_trace(trace)
        if len(steps) <= 3:
            return None
        n_remove = int(len(steps) * config.random_prune_ratio)
        remove_indices = set(random.sample(range(1, len(steps)), min(n_remove, len(steps) - 1)))
        parts, in_skip = [], False
        for i, step in enumerate(steps):
            if i in remove_indices:
                if not in_skip:
                    parts.append(SKIP_TOKEN)
                    in_skip = True
            else:
                in_skip = False
                parts.append(step)
        return "\n\n".join(parts)

    if condition in (
        Condition.C7_STEP_ENTROPY,
        Condition.C7_EXTRACT,
        Condition.C7_SCAFFOLD,
        Condition.C7_SCAFFOLD_LONG,
    ):
        steps, eat, acr, t_rec = _get_signals(llm, config, question, trace, trace_data, benchmark)
        if len(steps) <= 3:
            return None
        n_prune = int(len(steps) * 0.5)
        ranked = sorted(range(len(steps)), key=lambda i: eat[i])
        remove = set(ranked[:n_prune]) - {0}
        parts, in_skip = [], False
        for i, step in enumerate(steps):
            if i in remove:
                if not in_skip:
                    parts.append(SKIP_TOKEN)
                    in_skip = True
            else:
                in_skip = False
                parts.append(step)
        return "\n\n".join(parts)

    if condition == Condition.C11_NO_PLACEHOLDER:
        steps, eat, acr, t_rec = _get_signals(llm, config, question, trace, trace_data, benchmark)
        if len(steps) <= 3:
            return None
        labeled = classify_steps(steps, eat, acr, t_rec)
        retained = [s.text for s in labeled if s.label != StepLabel.NOISE]
        return "\n\n".join(retained)

    if condition == Condition.C12_NO_ANCHOR:
        steps, eat, acr, t_rec = _get_signals(llm, config, question, trace, trace_data, benchmark)
        if len(steps) <= 3 or t_rec is None:
            return None
        labeled = classify_steps(steps, eat, acr, t_rec)
        for ls in labeled:
            if ls.index == 0:
                ls.label = StepLabel.ANCHOR
                ls.reason = "first-step framing"
            elif ls.label == StepLabel.ANCHOR:
                ls.label = StepLabel.UNDECIDED
                ls.reason = "anchor-protection disabled"
        return compress_trace(labeled, max_retain_ratio=config.max_retain_ratio)

    return None


def _run_btla_batched(
    llm: LLM,
    condition: Condition,
    config: ConditionConfig,
    trace_data_list: list[dict],
    benchmark: str,
) -> list[dict]:
    """Batched BTLA: collect ALL prompts across ALL questions, generate in one call."""
    from .prompts import render_continuation_prompt

    all_prompts = []
    prompt_map = []  # (question_index, cut_index)

    for qi, td in enumerate(trace_data_list):
        trace = td["trace"]
        question = td["prompt"]
        steps = segment_trace(trace)

        if len(steps) <= 1:
            continue

        if condition == Condition.C14_OURS_BTLA:
            steps_data, eat, acr, t_rec = _get_signals(
                llm, config, question, trace, td, benchmark,
            )
            if len(steps_data) <= 3:
                continue
            labeled = classify_steps(steps_data, eat, acr, t_rec)
            retained = [s for s in labeled if s.label != StepLabel.NOISE]
            if len(retained) <= 1:
                continue

            n_cuts = min(len(retained), config.btla_max_completions)
            for ci in range(1, n_cuts + 1):
                retained_seen = 0
                parts = []
                in_skip = False
                for s in labeled:
                    if retained_seen >= ci:
                        break
                    if s.label == StepLabel.NOISE:
                        if not in_skip:
                            parts.append(SKIP_TOKEN)
                            in_skip = True
                    else:
                        in_skip = False
                        parts.append(s.text)
                        retained_seen += 1
                prefix = "\n".join(parts)
                all_prompts.append(render_continuation_prompt(llm, question, prefix, benchmark=benchmark))
                prompt_map.append((qi, ci))
        else:
            # C13: raw cumulative prefixes
            n_cuts = min(len(steps), config.btla_max_completions)
            for ci in range(1, n_cuts + 1):
                prefix = "\n".join(steps[:ci])
                all_prompts.append(render_continuation_prompt(llm, question, prefix, benchmark=benchmark))
                prompt_map.append((qi, ci))

    print(f"  BTLA batching {len(all_prompts)} total completions across {len(trace_data_list)} questions...")
    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)

    if all_prompts:
        outputs = llm.generate(all_prompts, params)
    else:
        outputs = []

    # Group answers by question
    from collections import defaultdict
    question_answers: dict[int, list[tuple[str, str]]] = defaultdict(list)
    for out, (qi, ci) in zip(outputs, prompt_map):
        text = out.outputs[0].text
        m = re.search(r"</think>(.*)", text, re.DOTALL)
        ans = m.group(1).strip() if m else text.strip()
        norm = normalize_answer(ans)
        if norm:
            question_answers[qi].append((norm, ans))

    # Build results
    results = []
    for qi, td in enumerate(trace_data_list):
        answers = question_answers.get(qi, [])
        if not answers:
            denoised = td["answer"]
        else:
            counts = Counter(norm for norm, _ in answers)
            best_norm = counts.most_common(1)[0][0]
            denoised = next(raw for norm, raw in answers if norm == best_norm)

        results.append({
            "id": td["id"],
            "gold": td.get("gold"),
            "original_answer": td["answer"],
            "denoised_answer": denoised,
        })

    return results


def _run_single(
    llm: LLM,
    condition: Condition,
    config: ConditionConfig,
    handler,
    trace_data: dict,
    benchmark: str = "math500",
) -> dict:
    question = trace_data["prompt"]
    trace = trace_data["trace"]
    original_answer = trace_data["answer"]

    denoised_answer = handler(
        llm, config, question, trace, original_answer, trace_data,
        benchmark=benchmark,
    )

    return {
        "id": trace_data["id"],
        "gold": trace_data.get("gold"),
        "original_answer": original_answer,
        "denoised_answer": denoised_answer,
    }


# ---------------------------------------------------------------------------
# Condition handlers
# ---------------------------------------------------------------------------
# Every handler has the signature:
#   (llm, config, question, trace, original_answer, trace_data, benchmark="math500") -> str
# ``trace_data`` carries an optional ``_signals`` key with pre-computed data.


def _c0_baseline(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    return original_answer


def _c3_commitment_cut(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer
    if t_rec is None:
        return original_answer
    cut_trace = "\n\n".join(steps[: t_rec + 1])
    return reanswer(llm, question, cut_trace, temperature=config.temperature, max_tokens=config.reanswer_max_tokens, benchmark=benchmark)


def _c4_anchor_preserve(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer
    labeled = classify_steps(steps, eat, acr, t_rec)
    compressed = compress_trace(labeled, max_retain_ratio=config.max_retain_ratio)
    return reanswer(llm, question, compressed, temperature=config.temperature, benchmark=benchmark)


def _c6_random_prune(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    steps = segment_trace(trace)
    if len(steps) <= 3:
        return original_answer

    n_remove = int(len(steps) * config.random_prune_ratio)
    remove_indices = set(
        random.sample(range(1, len(steps)), min(n_remove, len(steps) - 1)),
    )

    parts = []
    in_skip = False
    for i, step in enumerate(steps):
        if i in remove_indices:
            if not in_skip:
                parts.append(SKIP_TOKEN)
                in_skip = True
        else:
            in_skip = False
            parts.append(step)

    compressed = "\n\n".join(parts)
    return reanswer(llm, question, compressed, temperature=config.temperature, benchmark=benchmark)


def _c7_step_entropy(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """Step Entropy reimplementation.

    Uses pre-computed EAT from signals when available, otherwise zeros.
    """
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer

    n_prune = int(len(steps) * 0.5)
    ranked = sorted(range(len(steps)), key=lambda i: eat[i])
    remove = set(ranked[:n_prune]) - {0}

    parts = []
    in_skip = False
    for i, step in enumerate(steps):
        if i in remove:
            if not in_skip:
                parts.append(SKIP_TOKEN)
                in_skip = True
        else:
            in_skip = False
            parts.append(step)

    compressed = "\n\n".join(parts)
    return reanswer(llm, question, compressed, temperature=config.temperature, benchmark=benchmark)


def _c8_baee_earlyexit(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """BAEE-style early exit: find commitment, decode answer from prefix."""
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer
    if t_rec is None:
        return original_answer
    return acr[t_rec] if acr[t_rec] else original_answer


def _c9_sc2(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """SC@2: generate a second independent trace, length-weighted majority vote.

    Sample 1 = reused C0 trace, sample 2 = fresh independent generation.
    Total cost = 2.0x. When answers agree, return that answer. When they
    disagree, use length-weighted tie-break: prefer the answer from the
    shorter trace (shorter reasoning = higher confidence heuristic,
    per research plan C9 spec).
    """
    messages = [{"role": "user", "content": question}]
    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=16384)
    outputs = llm.chat([messages], params)
    second_text = outputs[0].outputs[0].text

    m = re.search(r"</think>(.*)", second_text, re.DOTALL)
    second_answer = m.group(1).strip() if m else second_text.strip()

    # Extract second trace for fair length comparison
    m2 = re.search(r"</think>", second_text)
    second_trace = second_text[:m2.start()].strip() if m2 else second_text.strip()

    a0 = normalize_answer(original_answer)
    a1 = normalize_answer(second_answer)

    if a0 == a1:
        return original_answer

    # Length-weighted tie-break: shorter trace = more confident
    if len(second_trace) < len(trace):
        return second_answer
    return original_answer


def _c11_no_placeholder(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """C4 but with direct deletion instead of [SKIP]."""
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer
    labeled = classify_steps(steps, eat, acr, t_rec)
    retained = [s.text for s in labeled if s.label != StepLabel.NOISE]
    compressed = "\n\n".join(retained)
    return reanswer(llm, question, compressed, temperature=config.temperature, benchmark=benchmark)


def _c12_no_anchor(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """C4 ablation: classify steps like C4 but ignore anchor protection.

    All post-commitment steps with low EAT are treated as NOISE regardless
    of anchor status (plan, ACR-flip, code, etc.).  Only the first step is
    always kept.
    """
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer

    labeled = classify_steps(steps, eat, acr, t_rec)

    # Override: strip anchor protection -- only keep the first step
    # unconditionally; everything else that C4 would label NOISE stays
    # NOISE, and everything C4 would protect as ANCHOR (except step 0)
    # is downgraded to UNDECIDED so it competes on merit.
    for ls in labeled:
        if ls.index == 0:
            ls.label = StepLabel.ANCHOR
            ls.reason = "first-step framing"
        elif ls.label == StepLabel.ANCHOR:
            ls.label = StepLabel.UNDECIDED
            ls.reason = "anchor-protection disabled"

    compressed = compress_trace(labeled, max_retain_ratio=config.max_retain_ratio)
    return reanswer(llm, question, compressed, temperature=config.temperature, benchmark=benchmark)


def _c13_btla(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """BTLA replication: cut at transitions, continuation from each, mode-vote."""
    from .prompts import render_continuation_prompt

    steps = segment_trace(trace)
    if len(steps) <= 1:
        return original_answer

    n_cuts = min(len(steps), config.btla_max_completions)

    prompts = []
    for ci in range(1, n_cuts + 1):
        prefix = "\n".join(steps[:ci])
        prompts.append(render_continuation_prompt(llm, question, prefix, benchmark=benchmark))

    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)
    outputs = llm.generate(prompts, params)

    answers: list[tuple[str, str]] = []  # (normalized, raw)
    for out in outputs:
        text = out.outputs[0].text
        m = re.search(r"</think>(.*)", text, re.DOTALL)
        ans = m.group(1).strip() if m else text.strip()
        norm = normalize_answer(ans)
        if norm:
            answers.append((norm, ans))

    if not answers:
        return original_answer

    counts: Counter[str] = Counter(norm for norm, _ in answers)
    best_norm = counts.most_common(1)[0][0]
    # Return the first raw answer whose normalized form matches the mode.
    for norm, raw in answers:
        if norm == best_norm:
            return raw
    return original_answer


def _c14_ours_btla(llm, config, question, trace, original_answer, trace_data, benchmark="math500"):
    """OURS + BTLA: denoised prefix fed into BTLA-style aggregation."""
    steps, eat, acr, t_rec = _get_signals(
        llm, config, question, trace, trace_data, benchmark,
    )
    if len(steps) <= 3:
        return original_answer

    labeled = classify_steps(steps, eat, acr, t_rec)

    retained_steps = [s for s in labeled if s.label != StepLabel.NOISE]
    if len(retained_steps) <= 1:
        return original_answer

    from .prompts import render_continuation_prompt

    n_cuts = min(len(retained_steps), config.btla_max_completions)
    prompts = []
    for ci in range(1, n_cuts + 1):
        retained_seen = 0
        parts = []
        in_skip = False
        for s in labeled:
            if retained_seen >= ci:
                break
            if s.label == StepLabel.NOISE:
                if not in_skip:
                    parts.append(SKIP_TOKEN)
                    in_skip = True
            else:
                in_skip = False
                parts.append(s.text)
                retained_seen += 1
        prefix = "\n".join(parts)
        prompts.append(render_continuation_prompt(llm, question, prefix, benchmark=benchmark))

    params = SamplingParams(temperature=1.0, top_p=0.95, max_tokens=4096)
    outputs = llm.generate(prompts, params)

    answers: list[tuple[str, str]] = []  # (normalized, raw)
    for out in outputs:
        text = out.outputs[0].text
        m = re.search(r"</think>(.*)", text, re.DOTALL)
        ans = m.group(1).strip() if m else text.strip()
        norm = normalize_answer(ans)
        if norm:
            answers.append((norm, ans))

    if not answers:
        return original_answer

    counts: Counter[str] = Counter(norm for norm, _ in answers)
    best_norm = counts.most_common(1)[0][0]
    # Return the first raw answer whose normalized form matches the mode.
    for norm, raw in answers:
        if norm == best_norm:
            return raw
    return original_answer


_HANDLERS = {
    Condition.C0_BASELINE: _c0_baseline,
    Condition.C3_COMMITMENT_CUT: _c3_commitment_cut,
    Condition.C4_ANCHOR_PRESERVE: _c4_anchor_preserve,
    Condition.C4A_GREEDY: _c4_anchor_preserve,
    Condition.C4B_NONGREEDY: _c4_anchor_preserve,
    Condition.C6_RANDOM_PRUNE: _c6_random_prune,
    Condition.C7_STEP_ENTROPY: _c7_step_entropy,
    Condition.C7_EXTRACT: _c7_step_entropy,
    Condition.C7_SCAFFOLD: _c7_step_entropy,
    Condition.C7_SCAFFOLD_LONG: _c7_step_entropy,
    Condition.C8_BAEE_EARLYEXIT: _c8_baee_earlyexit,
    Condition.C9_SC2: _c9_sc2,
    Condition.C11_NO_PLACEHOLDER: _c11_no_placeholder,
    Condition.C12_NO_ANCHOR: _c12_no_anchor,
    Condition.C13_BTLA: _c13_btla,
    Condition.C14_OURS_BTLA: _c14_ours_btla,
}
