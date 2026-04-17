#!/usr/bin/env python3
"""Day 1: Generate C0 baseline traces for all must-have benchmarks."""

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

from vllm import LLM

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.data import load_benchmark, BENCHMARKS
from rethink.generate import generate_traces


DEFAULT_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
MUST_HAVE_BENCHMARKS = ["math500", "humaneval", "aime24"]


def main():
    parser = argparse.ArgumentParser(description="Generate C0 baseline traces")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--benchmarks", nargs="+", default=MUST_HAVE_BENCHMARKS,
                        choices=list(BENCHMARKS.keys()))
    parser.add_argument("--output-dir", type=Path, default=Path("results/traces"))
    parser.add_argument("--max-tokens", type=int, default=16384)
    parser.add_argument("--max-model-len", type=int, default=None,
                        help="vLLM max_model_len. Lower = more batching = faster. "
                             "Default: max_tokens + 2048. Try 8192 for faster runs.")
    parser.add_argument("--gpu-mem-util", type=float, default=0.95,
                        help="vLLM gpu_memory_utilization (default: 0.95)")
    parser.add_argument("--tensor-parallel", type=int, default=1)
    parser.add_argument("--kv-cache-dtype", default="auto",
                        help="KV cache dtype. fp8_e5m2 halves KV cache memory (recommended for large contexts)")
    parser.add_argument("--enforce-eager", action="store_true",
                        help="Disable CUDA graph compilation (saves ~30GB VRAM for KV cache)")
    parser.add_argument("--limit", type=int, default=None,
                        help="Limit number of questions per benchmark (for dev)")
    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model_len = args.max_model_len or (args.max_tokens + 2048)
    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tensor_parallel,
        max_model_len=model_len,
        gpu_memory_utilization=args.gpu_mem_util,
        kv_cache_dtype=args.kv_cache_dtype,
        enforce_eager=args.enforce_eager,
        trust_remote_code=True,
    )

    random.seed(42)
    np.random.seed(42)

    for bench in args.benchmarks:
        print(f"\n{'='*60}")
        print(f"Benchmark: {bench}")
        print(f"{'='*60}")

        questions = load_benchmark(bench)
        if args.limit:
            questions = questions[:args.limit]

        print(f"Loaded {len(questions)} questions")

        out_dir = args.output_dir / bench
        results = generate_traces(
            llm, questions, out_dir, bench, max_tokens=args.max_tokens,
        )

        golds = [r["gold"] for r in results if r.get("gold")]
        preds = [r["answer"] for r in results if r.get("gold")]
        correct = sum(
            1 for p, g in zip(preds, golds)
            if p and g and _rough_match(p, g)
        )
        print(f"C0 accuracy (rough): {correct}/{len(golds)} = {correct/max(len(golds),1)*100:.1f}%")
        print(f"Traces saved to: {out_dir}")


def _rough_match(pred: str, gold: str) -> bool:
    from rethink.evaluate import normalize_answer
    return normalize_answer(pred) == normalize_answer(gold)


if __name__ == "__main__":
    main()
