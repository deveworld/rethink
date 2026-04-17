#!/usr/bin/env python3
"""Re-reasoning ablation: C7 with short max_tokens (answer extraction only) vs long (re-reasoning).

This is the make-or-break experiment:
- C7-short (max_tokens=256): prune → close thinking → extract answer (Step Entropy style)
- C7-long (max_tokens=2048): prune → continue thinking → re-derive (our approach)

If C7-short regresses and C7-long gains → re-reasoning is the active ingredient.
"""
import argparse, json, sys, random, glob
from pathlib import Path
from collections import Counter

import numpy as np
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.segment import segment_trace
from rethink.compress import SKIP_TOKEN
from rethink.evaluate import normalize_answer, evaluate_accuracy, compute_repair_damage
from rethink.prompts import render_reanswer_prompt

random.seed(42)
np.random.seed(42)


def load_traces(traces_dir, benchmark):
    files = sorted(Path(traces_dir, benchmark).glob("*.json"))
    return [json.load(open(f)) for f in files]


def load_signals(signals_dir, benchmark):
    out = {}
    for f in sorted(Path(signals_dir, benchmark).glob("*.json")):
        d = json.load(open(f))
        out[d["id"]] = d
    return out


def build_c7_prompts(llm, traces, signals, benchmark):
    """Build C7-style pruned prompts for all traces."""
    prompts_per_trace = []
    for t in traces:
        sig = signals.get(t["id"])
        if sig is None or sig["n_steps"] <= 3:
            prompts_per_trace.append(None)
            continue

        steps = sig["steps"]
        eat = sig["eat"]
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

        compressed = "\n\n".join(parts)
        prompt = render_reanswer_prompt(llm, t["prompt"], compressed, benchmark=benchmark)
        prompts_per_trace.append(prompt)

    return prompts_per_trace


def run_ablation(llm, prompts, traces, max_tokens, label):
    """Run generation with a specific max_tokens and evaluate."""
    valid = [(i, p) for i, p in enumerate(prompts) if p is not None]

    tokenizer = llm.get_tokenizer()
    max_len = getattr(llm.llm_engine.model_config, 'max_model_len', 32768)

    batch_prompts = []
    batch_indices = []
    for i, p in valid:
        tok_len = len(tokenizer.encode(p))
        if tok_len + max_tokens <= max_len:
            batch_prompts.append(p)
            batch_indices.append(i)

    print(f"\n  [{label}] Generating {len(batch_prompts)} answers (max_tokens={max_tokens})...")
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    outputs = llm.generate(batch_prompts, params)

    answers = {}
    for out, idx in zip(outputs, batch_indices):
        answers[idx] = out.outputs[0].text.strip()

    # Build prediction list
    preds = []
    golds = []
    baseline_preds = []
    for i, t in enumerate(traces):
        gold = t.get("gold", "")
        if not gold:
            continue
        golds.append(gold)
        baseline_preds.append(t["answer"])
        if i in answers:
            preds.append(answers[i])
        else:
            preds.append(t["answer"])  # fallback to original

    acc = evaluate_accuracy(preds, golds)
    baseline_acc = evaluate_accuracy(baseline_preds, golds)
    rd = compute_repair_damage(baseline_preds, preds, golds)

    # Avg tokens generated
    gen_tokens = [len(out.outputs[0].token_ids) for out in outputs]
    avg_tokens = sum(gen_tokens) / max(len(gen_tokens), 1)

    print(f"  [{label}] Accuracy: {acc.accuracy:.1f}% (baseline: {baseline_acc.accuracy:.1f}%)")
    print(f"  [{label}] Gain: {acc.accuracy - baseline_acc.accuracy:+.1f}pp")
    print(f"  [{label}] Repair: {rd.repair} | Damage: {rd.damage} | Net: {rd.net}")
    print(f"  [{label}] Avg generated tokens: {avg_tokens:.0f}")
    print(f"  [{label}] Skipped (overflow): {len(valid) - len(batch_prompts)}")

    return {
        "label": label,
        "max_tokens": max_tokens,
        "accuracy": acc.accuracy,
        "baseline": baseline_acc.accuracy,
        "gain": acc.accuracy - baseline_acc.accuracy,
        "repair": rd.repair,
        "damage": rd.damage,
        "net": rd.net,
        "avg_gen_tokens": avg_tokens,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--benchmarks", nargs="+", default=["math500", "aime24"])
    parser.add_argument("--traces-dir", type=Path, default=Path("results/traces"))
    parser.add_argument("--signals-dir", type=Path, default=Path("results/signals"))
    parser.add_argument("--tensor-parallel", type=int, default=1)
    args = parser.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=8192,
        gpu_memory_utilization=0.95,
        kv_cache_dtype="fp8_e5m2",
        trust_remote_code=True,
    )

    for bench in args.benchmarks:
        traces = load_traces(args.traces_dir, bench)
        signals = load_signals(args.signals_dir, bench)

        if not traces:
            print(f"No traces for {bench}")
            continue

        print(f"\n{'='*60}")
        print(f"  RE-REASONING ABLATION: {bench.upper()}")
        print(f"{'='*60}")

        prompts = build_c7_prompts(llm, traces, signals, bench)

        results = []
        for max_tok, label in [
            (256, "C7-extract (Step Entropy style)"),
            (512, "C7-short"),
            (1024, "C7-medium"),
            (2048, "C7-long (our approach)"),
            (4096, "C7-full"),
        ]:
            r = run_ablation(llm, prompts, traces, max_tok, label)
            results.append(r)

        print(f"\n{'='*60}")
        print(f"  SUMMARY: {bench.upper()}")
        print(f"{'='*60}")
        print(f"  {'Label':<35} {'Gain':>8} {'Repair':>7} {'Damage':>7} {'AvgTok':>7}")
        print(f"  {'-'*67}")
        for r in results:
            print(f"  {r['label']:<35} {r['gain']:>+7.1f}pp {r['repair']:>6} {r['damage']:>7} {r['avg_gen_tokens']:>7.0f}")

    print("\n\nDONE")


if __name__ == "__main__":
    main()
