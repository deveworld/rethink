#!/usr/bin/env python3
"""Adversarial pass-2 pilot: validate that heavy [SKIP] editing doesn't break reanswer.

TriStore lesson: intermediate metrics can look healthy while end-to-end mechanism
is structurally broken. This pilot catches that failure mode on Day 1, not Day 5.

Protocol:
  1. Load 50 C0 traces from MATH-500
  2. For each trace, blast 80% of post-commitment steps with [SKIP]
  3. Run pass-2 reanswer
  4. Measure: parse success rate, accuracy vs C0, answer format compliance

Kill signal: <70% parse success OR >5pp accuracy drop from C0 → mechanism redesign needed.
"""

import argparse
import json
import re
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.segment import segment_trace
from rethink.compress import SKIP_TOKEN
from rethink.prompts import render_reanswer_prompt
from rethink.evaluate import normalize_answer


def main():
    parser = argparse.ArgumentParser(description="Adversarial pass-2 pilot")
    parser.add_argument("--model", required=True)
    parser.add_argument("--traces-dir", type=Path, default=Path("results/traces/math500"))
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--blast-ratio", type=float, default=0.8,
                        help="Fraction of steps to replace with [SKIP]")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    args = parser.parse_args()

    trace_files = sorted(args.traces_dir.glob("*.json"))[:args.n]
    if not trace_files:
        print(f"ERROR: No traces found in {args.traces_dir}")
        return

    print(f"Loading {len(trace_files)} traces...")
    traces = []
    for tf in trace_files:
        with open(tf) as f:
            traces.append(json.load(f))

    print(f"Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=8192,
        gpu_memory_utilization=0.95,
        trust_remote_code=True,
    )

    # Build adversarial prompts: keep first step + last step, blast everything else
    prompts_list = []
    metadata = []
    for t in traces:
        steps = segment_trace(t["trace"])
        if len(steps) <= 3:
            # Too short to blast — keep as-is
            compressed = t["trace"]
        else:
            n_blast = max(1, int((len(steps) - 2) * args.blast_ratio))
            # Keep step 0 (framing) and last step, blast middle
            kept = [steps[0]]
            blasted = 0
            for i in range(1, len(steps) - 1):
                if blasted < n_blast:
                    if not kept or kept[-1] != SKIP_TOKEN:
                        kept.append(SKIP_TOKEN)
                    blasted += 1
                else:
                    kept.append(steps[i])
            kept.append(steps[-1])
            compressed = "\n\n".join(kept)

        prompt = render_reanswer_prompt(llm, t["prompt"], compressed, benchmark="math500")
        prompts_list.append(prompt)
        metadata.append({
            "id": t["id"],
            "gold": t.get("gold", ""),
            "original_answer": t["answer"],
            "n_steps": len(segment_trace(t["trace"])),
        })

    print(f"\nGenerating {len(prompts_list)} adversarial reanswers...")
    params = SamplingParams(temperature=0.0, max_tokens=512)
    outputs = llm.generate(prompts_list, params)

    # Analyze results
    parse_ok = 0
    c0_correct = 0
    adv_correct = 0
    format_ok = 0  # has \boxed{}
    total = len(outputs)

    print(f"\n{'='*60}")
    print(f"ADVERSARIAL PILOT RESULTS (n={total}, blast={args.blast_ratio:.0%})")
    print(f"{'='*60}")

    for out, meta in zip(outputs, metadata):
        text = out.outputs[0].text.strip()
        gold = meta["gold"]

        # Parse success: non-empty output
        if text:
            parse_ok += 1

        # Format compliance: contains \boxed{}
        if r"\boxed{" in text:
            format_ok += 1

        # Accuracy
        if gold:
            if normalize_answer(meta["original_answer"]) == normalize_answer(gold):
                c0_correct += 1
            if normalize_answer(text) == normalize_answer(gold):
                adv_correct += 1

    has_gold = sum(1 for m in metadata if m["gold"])
    parse_rate = parse_ok / total * 100
    format_rate = format_ok / total * 100
    c0_acc = c0_correct / max(has_gold, 1) * 100
    adv_acc = adv_correct / max(has_gold, 1) * 100
    delta = adv_acc - c0_acc

    print(f"  Parse success:     {parse_ok}/{total} = {parse_rate:.1f}%")
    print(f"  \\boxed{{}} format: {format_ok}/{total} = {format_rate:.1f}%")
    print(f"  C0 accuracy:       {c0_correct}/{has_gold} = {c0_acc:.1f}%")
    print(f"  Adversarial acc:   {adv_correct}/{has_gold} = {adv_acc:.1f}%")
    print(f"  Delta:             {delta:+.1f}pp")
    print()

    # Kill signals
    kill = False
    if parse_rate < 70:
        print(f"  ⚠ KILL SIGNAL: Parse rate {parse_rate:.1f}% < 70%")
        kill = True
    if delta < -5:
        print(f"  ⚠ KILL SIGNAL: Accuracy drop {delta:.1f}pp > 5pp")
        kill = True

    if kill:
        print("\n  RECOMMENDATION: Mechanism redesign needed.")
        print("  Options: natural language bridge, explicit anchor insertion,")
        print("  or reduce blast ratio.")
    else:
        print("\n  ✓ Pass-2 mechanism appears robust to heavy editing.")
        print("  Proceed with main experiment.")

    print(f"{'='*60}")


if __name__ == "__main__":
    main()
