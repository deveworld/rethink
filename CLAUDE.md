# CLAUDE.md

## Project Status: NO-GO (2026-04-17)

Research project: "Entropy Pruning as Re-Reasoning Scaffold." **Kill condition hit.** The sign flip finding (+3.4pp) was an artifact of truncated context at max_model_len=8192. At proper baseline (16384), all variants produce zero or negative gain.

## What Happened

1. Session 1 (max_model_len=8192): baseline 66.0% MATH, 46.7% AIME (degraded by truncation)
   - C7-long appeared to give +3.4pp MATH (p=0.003), +10.0pp AIME
2. Session 2 (max_model_len=16384): baseline 66.8% MATH, 66.7% AIME (truncation resolved)
   - C7-long gives **-1.2pp** MATH, **+0.0pp** AIME → no gain
   - AIME24 baseline jumped 20pp because the 8192 truncation was devastating

The "re-reasoning scaffold" mechanism was actually recovering accuracy lost to truncation, not improving reasoning.

## Build & Run

```bash
uv sync
uv run pytest tests/ -v            # 108 unit tests
uv run python scripts/download_data.py
```

## Key Design Decisions (retained for reference)

- **Chat template mandatory**: All vLLM calls use `llm.chat()` for standard generation, `llm.generate()` with manually rendered chat template for continuation/reanswer. DeepSeek-R1 `continue_final_message` is incompatible.
- **`[SKIP]` placeholders**: Contiguous noise blocks replaced with single `[SKIP]`. Works for re-reasoning but breaks BTLA continuation diversity (C14 failure).
- **EAT via vLLM logprobs**: Entropy computed from top-20 logprobs at `</think>` boundary.
- **FP8 KV cache**: `kv_cache_dtype="fp8_e5m2"` doubles concurrency.
- **Batched execution**: All conditions use batched `llm.generate()` for ~17x speedup.

## Architecture

Pipeline: `segment → signals (EAT via logprobs) → compress (global entropy rank) → reanswer (re-reasoning)`

## Lessons Learned

1. **Always verify baselines match published benchmarks.** A 20pp gap (66% vs ~86% MATH-500) should have blocked all intervention experiments until resolved.
2. **max_model_len truncation silently degrades results.** vLLM truncates without warning; the degradation appeared as lower baseline accuracy, not as an error.
3. **Positive results on degraded baselines are suspect.** If your baseline is 20pp below published, any intervention that partially recovers the degradation will appear as a gain.
4. **AIME24 (n=30) is too small for reliable conclusions.** The +10pp "gain" at 8192 was entirely an artifact; at 16384 it's +0.0pp.
