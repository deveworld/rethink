# CLAUDE.md

## Project Status: NO-GO (2026-04-17)

Research project: "Entropy Pruning as Re-Reasoning Scaffold." **Kill condition hit.** The sign flip finding (+3.4pp) was an artifact of truncated context at max_model_len=8192. At proper baseline (16384), all variants produce zero or negative gain.

## What Happened

1. Session 1 (max_model_len=8192): baseline 66.0% MATH, 46.7% AIME (degraded)
   - C7-long appeared to give +3.4pp MATH, +10.0pp AIME
2. Session 2 (max_model_len=16384): baseline 66.8% MATH, 66.7% AIME
   - C7-long gives **-1.2pp** MATH, **+0.0pp** AIME → no gain
   - AIME24 +0.0pp with 0 repairs, 0 damage is a clean falsification

Two confounds were compounding:
- **Truncation**: primarily affected AIME24 (50% of traces cut off at 8192). Fixing this recovered +20pp on AIME24 but only +0.8pp on MATH-500.
- **Sampling mismatch**: DeepSeek published 94.3% on MATH-500 uses temperature=0.6, 64 samples. We used temperature=0.0 greedy. This likely explains most of the 27pp MATH-500 gap that persists even at 16384.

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

1. **Verify baselines AND understand the eval protocol.** Published 94.3% uses temperature=0.6 with 64 samples. Greedy gives very different numbers. We had truncation and sampling mismatch compounding.
2. **max_model_len should be at least 32768 for reasoning models.** 16384 was our hardware compromise. Official DeepSeek uses 32768. Use `enforce_eager=True` if VRAM is tight.
3. **Positive results on degraded baselines are suspect.** If your baseline is far below published, any intervention that partially recovers the degradation will appear as a gain.
4. **AIME24 (n=30) is too small for reliable conclusions.** The +10pp "gain" at 8192 was entirely an artifact; at 16384 it's +0.0pp.
