# ReThink: Entropy Pruning as Re-Reasoning Scaffold

> **Status: NO-GO (2026-04-17).** The core finding was an artifact of truncated context. See [Post-Mortem](#post-mortem) below.
>
> Blog post: [vLLM Silently Truncated My Reasoning Traces and I Didn't Notice for a Week](https://blog.worldsw.dev/rethink-vllm/)

Training-free method for improving LLM reasoning accuracy. Prunes low-entropy steps from reasoning traces using `[SKIP]` placeholders, then lets the model re-derive the answer from the pruned context with sufficient continuation budget.

## Post-Mortem

The paper's central claim — that entropy pruning + long continuation budget produces a "sign flip" from negative to positive gain — **does not hold at proper baselines**.

### What happened

1. **Session 1** ran at `max_model_len=8192`, which truncated 8% of MATH-500 and **50% of AIME24** traces. The resulting baselines were degraded:
   - MATH-500: 66.0% (published benchmark: ~86%)
   - AIME24: 46.7% (published: ~72%)

2. At this degraded baseline, the re-reasoning ablation showed a "sign flip":
   - C7-extract (256 tok): -22.8pp → C7-long (2048 tok): **+3.4pp** (p=0.003)
   - This appeared to be a real finding about continuation budget.

3. **Session 2** ran at `max_model_len=16384`, fixing most truncation:
   - MATH-500: 66.8% (+0.8pp from reduced truncation)
   - AIME24: **66.7%** (+20.0pp — half the traces were previously truncated)

4. At the corrected baseline, the sign flip **disappeared**:
   - C7-long (2048 tok): **-1.2pp** MATH-500, **+0.0pp** AIME24
   - No variant produced positive gain on MATH-500.

### Why the artifact occurred

The truncated baseline artificially lowered C0 accuracy. Pruning + re-reasoning appeared to help because:
- Truncated traces often cut off the final answer derivation
- Re-reasoning from a pruned (but structurally complete) scaffold could sometimes recover what truncation destroyed
- This was not "improving reasoning" — it was partially recovering accuracy lost to context truncation

### Lesson learned

**Always verify baselines match published benchmarks before interpreting intervention effects.** A 20pp gap between observed and published accuracy (MATH-500 66% vs ~86%) should have been a red flag before any intervention experiments were run.

## Session 1 Results (max_model_len=8192, INVALIDATED)

These results are retained for reference but **do not support the paper's claims**.

```
              MATH-500 (n=500)           AIME24 (n=30)
max_tokens   Gain    Repair/Damage     Gain    Repair/Damage
---------   ------   -------------    ------   -------------
   256      -22.8pp    11/125         -16.7pp     2/7        ← answer extraction
   512       -2.6pp    18/31           -3.3pp     4/5
  1024       +2.6pp    23/10          +13.3pp     4/0        ← apparent sign flip
  2048       +3.4pp    26/9           +10.0pp     3/0        ← appeared significant
```

## Session 2 Results (max_model_len=16384, DEFINITIVE)

```
              MATH-500 (n=500)           AIME24 (n=30)
max_tokens   Gain    Repair/Damage     Gain    Repair/Damage
---------   ------   -------------    ------   -------------
   256      -25.4pp     7/134         -23.3pp     0/7
   512       -5.6pp     9/37          -13.3pp     0/4
  1024       -1.2pp     6/12           -3.3pp     0/1
  2048       -1.2pp     5/11           +0.0pp     0/0        ← no gain
  4096       -0.6pp     6/9            +0.0pp     0/0
```

## Quick Start

```bash
uv sync
uv run pytest tests/ -v           # 108 tests
uv run python scripts/download_data.py
```

## Project Structure

```
src/rethink/
  segment.py        Step segmentation (transition markers + blank lines + code fences)
  signals.py        EAT via vLLM logprobs + ACR + commitment detection
  anchors.py        Rule-based anchor classification
  compress.py       Trace compression with [SKIP] placeholders
  reanswer.py       Pass 2: native continuation (batched)
  run_condition.py  All condition handlers (batched execution)
  evaluate.py       LaTeX normalization, AIME integer extraction, code execution
  analysis.py       Results tables, cost frontier, difficulty stratification

scripts/
  rereasoning_ablation.py   THE key experiment: max_tokens sweep
  day1_generate.py          C0 trace generation
  day2_compute_signals.py   EAT/ACR signal computation
  day3_run_experiment.py    Condition execution
  analyze_results.py        Results analysis
```

## Conditions Reference

| Condition | Description | MATH-500 (8192) | MATH-500 (16384) |
|---|---|---|---|
| C0 | Baseline | 66.0% | 66.8% |
| C7-extract | Entropy prune + extract (256 tok) | -22.8pp | -25.4pp |
| C7-scaffold | Entropy prune + re-reason (1024 tok) | +2.6pp | **-1.2pp** |
| C7-scaffold-long | Entropy prune + re-reason (2048 tok) | +3.4pp | **-1.2pp** |
| C9 | SC@2 (2x cost) | +4.2pp | not re-tested |
| C4 | Anchor-preserve (original method) | +0.2pp | not re-tested |
