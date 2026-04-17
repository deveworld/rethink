#!/usr/bin/env python3
"""Day 2: Pre-compute EAT and ACR signals offline on saved C0 traces.

Produces per-trace signal files so that condition runners (Day 3+) can
load pre-computed signals instead of recomputing them on every run.

Uses vLLM logprobs for EAT (correct chat template) — no HF model needed.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rethink.segment import segment_trace
from rethink.signals import compute_acr, compute_acr_and_eat, compute_eat_vllm, detect_commitment


DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
DEFAULT_BENCHMARKS = ["math500", "humaneval", "aime24"]


def load_traces(traces_dir: Path, benchmark: str) -> list[dict]:
    bench_dir = traces_dir / benchmark
    if not bench_dir.exists():
        return []
    return [json.load(open(tf)) for tf in sorted(bench_dir.glob("*.json"))]


def compute_signals_for_trace(
    trace_data: dict,
    llm,
    skip_eat: bool,
    benchmark: str = "math500",
) -> dict:
    """Segment a trace and compute ACR + EAT signals using vLLM."""
    question = trace_data["prompt"]
    trace = trace_data["trace"]

    steps = segment_trace(trace)
    n_steps = len(steps)

    if llm is not None and n_steps > 0:
        if skip_eat:
            acr = compute_acr(llm, question, steps, benchmark=benchmark)
            eat = [0.0] * n_steps
        else:
            # Single batched call for both ACR and EAT
            acr, eat = compute_acr_and_eat(llm, question, steps, benchmark=benchmark)
    else:
        acr = [None] * n_steps
        eat = [0.0] * n_steps

    t_rec = detect_commitment(eat, acr)

    return {
        "id": trace_data["id"],
        "steps": steps,
        "eat": eat,
        "acr": acr,
        "t_rec": t_rec,
        "n_steps": n_steps,
    }


def print_summary(all_signals: list[dict], benchmark: str) -> None:
    if not all_signals:
        print(f"  No signals for {benchmark}")
        return

    n = len(all_signals)
    total_steps = sum(s["n_steps"] for s in all_signals)
    mean_steps = total_steps / n if n else 0

    committed = [s for s in all_signals if s["t_rec"] is not None]
    n_committed = len(committed)
    if committed:
        mean_commit = sum(s["t_rec"] for s in committed) / n_committed
        mean_commit_frac = sum(
            s["t_rec"] / s["n_steps"] for s in committed if s["n_steps"] > 0
        ) / n_committed
    else:
        mean_commit = mean_commit_frac = 0.0

    eat_values = [e for s in all_signals for e in s["eat"] if e != 0.0]
    mean_eat = sum(eat_values) / len(eat_values) if eat_values else 0.0

    acr_non_none = sum(1 for s in all_signals for a in s["acr"] if a is not None)
    total_acr = sum(s["n_steps"] for s in all_signals)

    print(f"\n  === {benchmark} summary ({n} traces) ===")
    print(f"  Mean steps per trace:      {mean_steps:.1f}")
    print(f"  Traces with commitment:    {n_committed}/{n} ({100*n_committed/n:.0f}%)")
    if committed:
        print(f"  Mean commitment position:  {mean_commit:.1f}")
        print(f"  Mean commitment fraction:  {mean_commit_frac:.2f}")
    if eat_values:
        print(f"  Mean EAT (non-zero):       {mean_eat:.3f}")
    print(f"  ACR parse rate:            {acr_non_none}/{total_acr}"
          f" ({100*acr_non_none/max(total_acr,1):.0f}%)")


def main():
    parser = argparse.ArgumentParser(
        description="Day 2: Pre-compute EAT and ACR signals on saved C0 traces"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--benchmarks", nargs="+", default=DEFAULT_BENCHMARKS)
    parser.add_argument("--traces-dir", type=Path, default=Path("results/traces"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/signals"))
    parser.add_argument("--skip-eat", action="store_true",
                        help="Skip EAT computation (ACR-only commitment detection)")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=16384,
                        help="Needs to be large enough for longest trace prefix + answer tokens")
    parser.add_argument("--gpu-mem-util", type=float, default=0.95)
    parser.add_argument("--kv-cache-dtype", default="auto",
                        help="KV cache dtype. fp8_e5m2 halves KV cache memory")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Disable CUDA graph compilation (saves VRAM for KV cache)")
    args = parser.parse_args()

    print(f"Loading vLLM model: {args.model}")
    print(f"  EAT: {'SKIP (ACR-only)' if args.skip_eat else 'vLLM logprobs (top-20)'}")
    from vllm import LLM

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )

    t0 = time.time()
    grand_total = 0

    for bench in args.benchmarks:
        print(f"\n{'='*60}")
        print(f"Benchmark: {bench}")
        print(f"{'='*60}")

        traces = load_traces(args.traces_dir, bench)
        if not traces:
            print(f"  WARNING: No traces at {args.traces_dir / bench}, skipping")
            continue

        print(f"  Found {len(traces)} traces")
        out_dir = args.output_dir / bench
        out_dir.mkdir(parents=True, exist_ok=True)

        bench_signals = []
        for i, trace_data in enumerate(traces):
            signals = compute_signals_for_trace(trace_data, llm, args.skip_eat, benchmark=bench)
            bench_signals.append(signals)

            out_path = out_dir / f"{signals['id']}.json"
            with open(out_path, "w") as f:
                json.dump(signals, f, indent=2, ensure_ascii=False)

            if (i + 1) % 50 == 0 or (i + 1) == len(traces):
                print(f"  Processed {i+1}/{len(traces)} traces")

        grand_total += len(bench_signals)
        print_summary(bench_signals, bench)

    elapsed = time.time() - t0
    print(f"\nDone. {grand_total} traces in {elapsed:.1f}s")
    print(f"Signals saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
