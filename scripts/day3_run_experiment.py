#!/usr/bin/env python3
"""Day 3+: Run experimental conditions on saved C0 traces."""

import argparse
import json
import sys
from pathlib import Path

from vllm import LLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.conditions import Condition, MINIMUM_VIABLE, MINIMUM_VIABLE_V05, MINIMUM_BENCHMARKS, get_config
from rethink.data import load_benchmark
from rethink.run_condition import run_condition


DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"


def main():
    parser = argparse.ArgumentParser(description="Run experimental conditions")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="Conditions to run (e.g. C0 C3 C4). Default: minimum viable set")
    parser.add_argument("--v05", action="store_true",
                        help="Use MINIMUM_VIABLE_V05 condition set (re-reasoning ablation)")
    parser.add_argument("--benchmarks", nargs="+", default=MINIMUM_BENCHMARKS)
    parser.add_argument("--traces-dir", type=Path, default=Path("results/traces"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/conditions"))
    parser.add_argument("--signals-dir", type=Path, default=None,
                        help="Directory with pre-computed signals (from day2_compute_signals.py). "
                             "If set, condition runners load signals from here instead of recomputing.")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-mem-util", type=float, default=0.95)
    parser.add_argument("--kv-cache-dtype", default="fp8_e5m2",
                        help="KV cache dtype. fp8_e5m2 doubles concurrency (default)")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Disable CUDA graph compilation (saves VRAM for KV cache)")
    args = parser.parse_args()

    if args.conditions:
        conditions = [Condition(c) for c in args.conditions]
    elif args.v05:
        conditions = MINIMUM_VIABLE_V05
    else:
        conditions = MINIMUM_VIABLE

    print(f"Loading model: {args.model}")
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )

    all_summaries = []

    for bench in args.benchmarks:
        traces_path = args.traces_dir / bench
        if not traces_path.exists():
            print(f"WARNING: No traces for {bench} at {traces_path}, skipping")
            continue

        problems = load_benchmark(bench)

        for cond in conditions:
            if cond == Condition.C0_BASELINE:
                continue

            print(f"\n{'='*60}")
            print(f"Condition: {cond.value} | Benchmark: {bench}")
            print(f"{'='*60}")

            config = get_config(cond)
            out_dir = args.output_dir / cond.value / bench

            # Resolve per-benchmark signals directory if provided
            bench_signals = None
            if args.signals_dir is not None:
                bench_signals = args.signals_dir / bench
                if not bench_signals.exists():
                    bench_signals = None

            summary = run_condition(
                llm, cond, config, traces_path, out_dir, bench,
                problems=problems,
                signals_dir=bench_signals,
            )
            all_summaries.append(summary)

            print(f"  Accuracy: {summary['accuracy']:.1f}% (baseline: {summary['baseline_accuracy']:.1f}%)")
            print(f"  Gain: {summary['gain']:+.1f}pp")
            print(f"  Repair: {summary['repair']} | Damage: {summary['damage']} | Net: {summary['net']}")

    results_table = args.output_dir / "results_table.json"
    with open(results_table, "w") as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nResults table saved to: {results_table}")

    _print_results_table(all_summaries)


def _print_results_table(summaries: list[dict]):
    if not summaries:
        return

    benchmarks = sorted(set(s["benchmark"] for s in summaries))
    conditions = sorted(set(s["condition"] for s in summaries))

    header = f"{'Condition':<12}" + "".join(f"{'|':>2}{b:>12}" for b in benchmarks)
    print(f"\n{header}")
    print("-" * len(header))

    for cond in conditions:
        row = f"{cond:<12}"
        for bench in benchmarks:
            match = [s for s in summaries if s["condition"] == cond and s["benchmark"] == bench]
            if match:
                s = match[0]
                row += f"{'|':>2}{s['gain']:>+8.1f}pp  "
            else:
                row += f"{'|':>2}{'-':>12}"
        print(row)


if __name__ == "__main__":
    main()
