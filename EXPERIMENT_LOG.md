# Experiment Log: Re-Reasoning Ablation & Condition Sweep

## GPU Session 2: RTX PRO 6000, 2026-04-17 - KILL CONDITION HIT

### Setup
- max_model_len=16384 (up from 8192), FP8 KV cache, enforce_eager for 32768 (failed, fell back to 16384)
- Same model: DeepSeek-R1-Distill-Qwen-32B

### C0 Baseline (max_model_len=16384)
| Benchmark | 8192 baseline | 16384 baseline | Change |
|---|---|---|---|
| MATH-500 | 66.0% | **66.8%** | +0.8pp |
| AIME24 | 46.7% | **66.7%** | **+20.0pp** |

AIME24 jumped 20pp because the 8192 baseline was severely truncated (50% of traces).

### Re-Reasoning Ablation (16384 baseline) - NO-GO

**MATH-500** (baseline 66.8%):
```
C7-extract (256 tok)   -25.4pp   repair=7   damage=134
C7-short   (512 tok)    -5.6pp   repair=9   damage=37
C7-medium (1024 tok)    -1.2pp   repair=6   damage=12
C7-long   (2048 tok)    -1.2pp   repair=5   damage=11
C7-full   (4096 tok)    -0.6pp   repair=6   damage=9
```

**AIME24** (baseline 66.7%):
```
C7-extract (256 tok)   -23.3pp   repair=0   damage=7
C7-short   (512 tok)   -13.3pp   repair=0   damage=4
C7-medium (1024 tok)    -3.3pp   repair=0   damage=1
C7-long   (2048 tok)    +0.0pp   repair=0   damage=0
C7-full   (4096 tok)    +0.0pp   repair=0   damage=0
```

### Side-by-Side Comparison: Session 1 vs Session 2

**MATH-500:**
| Variant | Session 1 (baseline 66.0%) | Session 2 (baseline 66.8%) | Δ |
|---|---|---|---|
| C7-extract (256) | -22.8pp | -25.4pp | worse |
| C7-short (512) | -2.6pp | -5.6pp | worse |
| C7-medium (1024) | **+2.6pp** | **-1.2pp** | **sign flipped** |
| C7-long (2048) | **+3.4pp** | **-1.2pp** | **sign flipped** |
| C7-full (4096) | +1.6pp | -0.6pp | **sign flipped** |

**AIME24:**
| Variant | Session 1 (baseline 46.7%) | Session 2 (baseline 66.7%) | Δ |
|---|---|---|---|
| C7-extract (256) | -16.7pp | -23.3pp | worse |
| C7-short (512) | -3.3pp | -13.3pp | worse |
| C7-medium (1024) | **+13.3pp** | **-3.3pp** | **sign flipped** |
| C7-long (2048) | **+10.0pp** | **+0.0pp** | **collapsed** |
| C7-full (4096) | +6.7pp | +0.0pp | **collapsed** |

### Root Cause Analysis

The degraded 8192 baseline suffered from two compounding effects:

1. **Direct truncation damage**: Traces cut off at 8192 tokens lost their final derivation steps. The model's answer extraction from a truncated trace often failed, lowering C0 accuracy.

2. **Artificial "recovery" via re-reasoning**: When re-reasoning from a pruned scaffold (which retained structural completeness even if individual steps were removed), the model could sometimes re-derive what truncation had destroyed. This appeared as "gain" from pruning + re-reasoning but was actually recovery of truncation damage.

3. **Why AIME24 was most affected**: AIME problems produce longer reasoning traces. At max_model_len=8192, 50% of AIME traces were truncated vs 8% of MATH-500. This explains why AIME24 showed the largest apparent gains (+10-13pp) that were entirely artifactual.

### Methodology Note

The ablation script (`rereasoning_ablation.py`) hardcodes `max_model_len=8192` for the reanswer LLM, even though traces were generated at 16384. This is acceptable because:
- The **baseline answers** come from the 16384-generated trace files (non-truncated, correct)
- **Pruned traces** are ~50% shorter than originals (~4K tokens avg), well within 8192
- The test is: "does pruning + reanswer improve on the non-truncated original answer?" Answer: no.
- Some overflow at 4096 max_tokens (prompt + 4096 > 8192), but results show the pattern clearly even at 256-2048 where no overflow occurs

### Infrastructure Notes (Session 2)

- **max_model_len=32768 failed**: 32B model (61GB) + CUDA graphs (~30GB) left no room for KV cache. `num_gpu_blocks=0` even with FP8.
- **enforce_eager tried**: Disabled CUDA graphs, giving 25.8GB KV cache (212K tokens). But throughput was only 7.65 tok/s, estimated 5+ hours for MATH-500.
- **max_model_len=16384 worked**: CUDA graphs fit, FP8 KV cache gave 212K tokens. Throughput ramped to 800+ tok/s after continuous batching stabilized.
- Day 1 (traces): ~50 min for math500+aime24+humaneval
- Day 2 (signals): ~80 min for math500+aime24
- Ablation: ~20 min for 5 variants × 2 benchmarks

### Baseline gap analysis

| | Our measurement | DeepSeek published | Gap |
|---|---|---|---|
| MATH-500 @ 8192 | 66.0% | 94.3% | -28.3pp |
| MATH-500 @ 16384 | 66.8% | 94.3% | -27.5pp |
| AIME24 @ 8192 | 46.7% | 72.6% | -25.9pp |
| AIME24 @ 16384 | 66.7% | 72.6% | -5.9pp |

Fixing `max_model_len` recovered +20pp on AIME24 but only +0.8pp on MATH-500. The MATH-500 gap (27.5pp) is NOT explained by truncation. The likely cause is **sampling mismatch**: DeepSeek's published 94.3% uses `temperature=0.6, top_p=0.95` with 64 samples per query (pass@1 estimation). We used `temperature=0.0` (greedy, single sample). We also used a system prompt, while the official recommendation is no system prompt for R1 models.

Despite the MATH-500 baseline being unreliable for multiple reasons, the **AIME24 result (+0.0pp at 16384 with 0 repairs, 0 damage) is a clean falsification** of the sign flip claim. The method changed nothing when truncation was fixed.

### Conclusion: NO-GO

The sign flip that was the paper's core claim (+3.4pp at 2048 tok on MATH-500) does not hold. The AIME24 +0.0pp result at 16384 is definitive. The MATH-500 result is also negative (-1.2pp) but the 27pp baseline gap means our MATH-500 numbers are suspect for additional reasons beyond truncation.

### Lessons Learned

1. **Verify baselines against published numbers AND understand the eval protocol.** Published 94.3% uses temperature=0.6 with 64 samples. Greedy decoding gives very different numbers. We had both truncation and sampling mismatch compounding.

2. **Positive results on degraded baselines cannot be trusted.** Any intervention that partially reverses the degradation mechanism will appear as a gain. The "sign flip" was not a property of the pruning method; it was a property of the broken baseline.

3. **Small benchmarks amplify artifacts.** AIME24 (n=30) showed the most dramatic apparent gains (+13.3pp) and the most dramatic collapse (+13.3pp → -3.3pp). With n=30, a single problem flip changes accuracy by 3.3pp.

4. **`max_model_len` should be at least 32768 for reasoning models.** 16384 was our hardware compromise. Official DeepSeek `vllm serve` uses 32768. Even at 16384, AIME24 was still 5.9pp below published. If you can't fit 32768, use `enforce_eager=True` to free CUDA graph memory.

**Instance destroyed.** No further GPU work planned.

---

## GPU Session 1: RTX PRO 6000, 2026-04-16 - INVALIDATED BY SESSION 2

> **Warning**: All positive results from this session (C7 +3.4pp, etc.) are artifacts of degraded baseline due to max_model_len=8192 truncation. Session 2 (16384) showed these gains disappear at a proper baseline. Retained for historical record only.

---

### Infrastructure

- **Model:** DeepSeek-R1-Distill-Qwen-32B (FP16, ~64GB VRAM for weights)
- **GPU:** NVIDIA RTX PRO 6000 Blackwell Server Edition, 98GB
- **Serving:** vLLM 0.19, FP8 KV cache (`fp8_e5m2`), `max_model_len=8192`
- **Attention backend:** FlashInfer (auto-selected over Triton)
- **Chunked prefill:** enabled, `max_num_batched_tokens=16384`
- **KV cache capacity:** 212,576 tokens (~25.95 GiB), max concurrency ~26x at 8192 tokens/request
- **Model load time:** 8.61s for weights (61.06 GiB), 9.33s total loading, 41.33s full engine init
- **Known limitation:** `max_model_len=8192` truncated ~8% of MATH-500 traces and ~50% of AIME24 traces, substantially degrading baseline accuracy below published benchmarks

---

### C0 Baseline Generation

| Benchmark  | Traces | Accuracy | Expected (published) | Degradation Cause        |
|------------|--------|----------|----------------------|--------------------------|
| MATH-500   | 500    | 66.0%    | ~86%                 | Truncation at 8192 tokens |
| AIME24     | 30     | 46.7%    | ~72%                 | Truncation at 8192 tokens |
| HumanEval  | 164    | 0.0%     | N/A                  | Code eval pipeline bug    |

---

### Signal Computation (Day 2)

- **EAT (Entropy at Thinking):** computed via vLLM logprobs (top-20)
- **ACR (Answer Commitment Ratio):** computed via forced answer generation at each step boundary
- **Commitment detection rates:**
  - MATH-500: 52%
  - AIME24: 43%
  - HumanEval: 96%
- **Post-commitment fraction** (fraction of reasoning steps after commitment point):
  - MATH-500: 67%
  - AIME24: 74%
  - HumanEval: 62%

---

### Adversarial Pilot

- **Setup:** 50 MATH-500 traces, 80% `[SKIP]` blast (aggressive pruning)
- **Parse success:** 100%
- **Accuracy drop:** -6.0pp (62% baseline to 56%)
- **Verdict:** mechanism works structurally (all traces parsed, edits applied), but 80% blast rate is too aggressive; the accuracy drop confirms real content is being removed

---

### Condition Results -- MATH-500 (n=500)

| Condition             | Accuracy | Gain     | Repair | Damage | Net  |
|-----------------------|----------|----------|--------|--------|------|
| C0 baseline           | 66.0%    | --       | --     | --     | --   |
| C3 commitment cut     | 64.0%    | -2.0pp   | 5      | 15     | -10  |
| C4 anchor-preserve    | 66.2%    | +0.2pp   | 1      | 0      | +1   |
| C7 step entropy       | 69.8%    | +3.8pp   | 28     | 9      | +19  |
| C8 BAEE early exit    | 34.0%    | -32.0pp  | 1      | 161    | -160 |
| C9 SC@2               | 70.2%    | +4.2pp   | 22     | 1      | +21  |
| C12 no-anchor         | 67.6%    | +1.6pp   | 13     | 5      | +8   |

---

### Condition Results -- AIME24 (n=30)

| Condition             | Accuracy | Gain     | Repair | Damage | Net  |
|-----------------------|----------|----------|--------|--------|------|
| C0 baseline           | 46.7%    | --       | --     | --     | --   |
| C3 commitment cut     | 43.3%    | -3.3pp   | 0      | 1      | -1   |
| C4 anchor-preserve    | 46.7%    | +0.0pp   | 0      | 0      | 0    |
| C7 step entropy       | 63.3%    | +16.7pp  | 4      | 0      | +4   |
| C8 BAEE early exit    | 40.0%    | -6.7pp   | 0      | 3      | -3   |
| C9 SC@2               | 63.3%    | +16.7pp  | 5      | 0      | +5   |
| C12 no-anchor         | 50.0%    | +3.3pp   | 0      | 1      | -1   |
| C13 BTLA              | 70.0%    | +23.3pp  | 8      | 1      | +7   |
| C14 OURS+BTLA         | 33.3%    | -13.3pp  | 2      | 6      | -4   |

---

### HumanEval -- All 0.0%

All conditions (C0 through C12) returned 0.0% accuracy on HumanEval (n=164). This is an evaluation pipeline bug: rough string matching was used instead of actual code execution, and the matching heuristic failed across the board. Code execution sandboxing was not set up on the GPU instance. HumanEval results are therefore **not interpretable** and excluded from analysis.

---

### GO/NO-GO Decisions

**GO/NO-GO #1 -- C4 (anchor-preserve) on MATH-500:**
- Result: +0.2pp gain, 1 repair, 0 damage
- Verdict: **SOFT GO** -- no regression detected, but the +0.2pp effect is extremely weak and not statistically meaningful on n=500. Anchor preservation alone does not produce a useful intervention.

**GO/NO-GO #2 -- C14 (OURS+BTLA) vs C13 (BTLA alone) on AIME24:**
- C13 (BTLA alone): +23.3pp (8 repair, 1 damage)
- C14 (OURS+BTLA): -13.3pp (2 repair, 6 damage)
- Verdict: **FAIL** -- Combining our method with BTLA catastrophically destroys the BTLA gain. C14 (-13.3pp) is 36.7pp worse than C13 (+23.3pp). The orthogonality claim -- that our pruning is complementary to BTLA -- is dead.

**PIVOT triggered:** The orthogonality claim is falsified. Our `[SKIP]` token pruning actively interferes with BTLA's continuation diversity mechanism.

---

### Re-Reasoning Ablation (THE KEY EXPERIMENT)

This ablation isolates the contribution of re-reasoning length by varying `max_tokens` for the re-reasoning pass while holding the pruning strategy (C7 step entropy) constant. The conditions test answer-extraction-only (256 tokens) through full re-reasoning (4096 tokens).

#### MATH-500 (baseline: 66.0%)

```
Label                                   Gain  Repair  Damage  AvgTok
-------------------------------------------------------------------
C7-extract (Step Entropy style)       -22.8pp     11     125     190
C7-short                               -2.6pp     18      31     252
C7-medium                              +2.6pp     23      10     271
C7-long (our approach)                 +3.4pp     26       9     283
C7-full                                +1.6pp     17       9     279
```

| Variant                          | max_tokens | n   | Accuracy | Gain    | Repair | Damage | Net  | Avg Tokens | Overflow → baseline |
|----------------------------------|------------|-----|----------|---------|--------|--------|------|------------|---------------------|
| C7-extract (Step Entropy style)  | 256        | 500 | 43.2%    | -22.8pp | 11     | 125    | -114 | 190        | 0                   |
| C7-short                         | 512        | 500 | 63.4%    | -2.6pp  | 18     | 31     | -13  | 252        | 0                   |
| C7-medium                        | 1024       | 500 | 68.6%    | +2.6pp  | 23     | 10     | +13  | 271        | 1                   |
| C7-long (our approach)           | 2048       | 500 | 69.4%    | +3.4pp  | 26     | 9      | +17  | 283        | 2                   |
| C7-full                          | 4096       | 500 | 67.6%    | +1.6pp  | 17     | 9      | +8   | 279        | 26                  |

> **Note**: Overflow prompts (prompt + max_tokens > max_model_len=8192) fall back to the baseline answer and remain in the evaluation denominator. The "Overflow → baseline" column shows how many traces used this fallback, diluting gains toward baseline accuracy. This explains C7-full's lower gain (+1.6pp): 26 traces received no re-reasoning.

**Key observations (MATH-500):**
- The swing from extract-only to our approach is **26.2pp** (43.2% to 69.4%). Re-reasoning is the dominant active ingredient.
- Extract-only (C7-extract) is catastrophic: -22.8pp, 125 damaged problems. This explains why Step Entropy's reported architecture (extract answer from pruned trace) regresses: it never re-reasons.
- The sweet spot is `max_tokens=1024-2048`. Going to 4096 hurts slightly (+1.6pp vs +3.4pp), likely because 26 traces were skipped due to prompt overflow at `max_model_len=8192`.
- Average generated tokens plateau around 271-283 regardless of budget (1024-4096), suggesting the model naturally stops re-reasoning at ~280 tokens.

#### AIME24 (baseline: 46.7%)

```
Label                                   Gain  Repair  Damage  AvgTok
-------------------------------------------------------------------
C7-extract (Step Entropy style)       -16.7pp      2       7     190
C7-short                               -3.3pp      4       5     334
C7-medium                             +13.3pp      4       0     452
C7-long (our approach)                +10.0pp      3       0     601
C7-full                                +6.7pp      2       0     666
```

| Variant                          | max_tokens | n  | Accuracy | Gain    | Repair | Damage | Net  | Avg Tokens | Overflow → baseline |
|----------------------------------|------------|----|----------|---------|--------|--------|------|------------|---------------------|
| C7-extract (Step Entropy style)  | 256        | 30 | 30.0%    | -16.7pp | 2      | 7      | -5   | 190        | 1                   |
| C7-short                         | 512        | 30 | 43.3%    | -3.3pp  | 4      | 5      | -1   | 334        | 1                   |
| C7-medium                        | 1024       | 30 | 60.0%    | +13.3pp | 4      | 0      | +4   | 452        | 1                   |
| C7-long (our approach)           | 2048       | 30 | 56.7%    | +10.0pp | 3      | 0      | +3   | 601        | 1                   |
| C7-full                          | 4096       | 30 | 53.3%    | +6.7pp  | 2      | 0      | +2   | 666        | 10                  |

> **Note**: Same overflow handling as MATH-500. Overflow prompts fall back to baseline answer and remain in n. One trace had ≤3 steps (no pruning possible), also falling back to baseline.

**Key observations (AIME24):**
- Extract-only is again catastrophic: -16.7pp. The 26.7pp swing (30.0% to 56.7%) confirms re-reasoning is the active ingredient on harder problems too.
- Zero damage once `max_tokens >= 1024` -- the model reliably self-corrects when given enough room.
- The sweet spot on AIME24 is `max_tokens=1024` (+13.3pp), not 2048. Longer re-reasoning slightly hurts, possibly due to the model over-thinking or the prompt overflow issue (10 of 30 traces skipped at 4096).
- AIME24 re-reasoning uses more tokens than MATH-500 (452-666 vs 271-283), consistent with harder problems needing longer reasoning chains.
- Small n (29-30) means individual results are noisy, but the monotonic trend from extract to medium is robust.

---

### Key Findings

1. **Re-reasoning is the active ingredient.** The 26pp swing on MATH-500 (43.2% to 69.4%) and 27pp swing on AIME24 (30.0% to 56.7%) between extract-only and re-reasoning definitively shows that the model must re-reason over pruned traces, not merely extract answers from them.

2. **Step Entropy's regression is explained by its answer-extraction-only architecture.** C7-extract replicates Step Entropy's approach (prune then extract) and produces -22.8pp on MATH-500. Our C7 full method uses the same pruning but adds re-reasoning, yielding +3.8pp. The difference is entirely in the re-reasoning pass.

3. **Anchor preservation adds no value over global entropy pruning.** C4 (anchor-preserve) gains only +0.2pp on MATH-500 and +0.0pp on AIME24. C12 (no-anchor, global entropy pruning) gains +1.6pp / +3.3pp. Preserving the anchor step is unnecessary overhead.

4. **[SKIP] tokens break BTLA continuation diversity.** C13 (BTLA alone) achieves +23.3pp on AIME24, but C14 (our pruning + BTLA) collapses to -13.3pp. The `[SKIP]` token replacements in pruned traces corrupt the prefix that BTLA uses to branch continuations, destroying its diversity mechanism.

5. **ACR-based forced answers are unreliable.** C8 (BAEE early exit using ACR scores) produces -32.0pp on MATH-500, with 161 problems damaged. The ACR signal from forced answer generation at step boundaries is too noisy to use as an early-exit criterion.

---

### Bugs Encountered and Fixed

1. **HumanEval ID with "/" causing path errors.** HumanEval problem IDs contain "/" characters (e.g., `HumanEval/0`), which caused filesystem path construction to fail when saving per-problem result files. Fixed by sanitizing IDs before use in paths.

2. **`continue_final_message` incompatible with DeepSeek-R1 chat template.** The vLLM `continue_final_message=True` parameter, used to continue generation from a partial assistant message, is incompatible with DeepSeek-R1's chat template which includes `<think>` tags. This caused malformed prompts. Workaround: construct the prompt manually rather than relying on the chat template continuation feature.

3. **`max_tokens=256` too short for re-reasoning.** The initial C4 run used `max_tokens=256` for the re-reasoning pass, producing -46.6pp. Root cause: 256 tokens is only enough to extract an answer, not to re-reason. Increasing to 2048 tokens resolved the issue (C4 went from -46.6pp to +0.2pp). This was the bug that motivated the full re-reasoning ablation.

4. **`logprobs=50` exceeds vLLM max of 20.** The initial EAT computation requested `logprobs=50`, but vLLM caps logprobs at 20. Reduced to `logprobs=20`.

5. **Prompt overflow at `max_model_len=8192` for long traces.** When the original trace plus the re-reasoning prompt exceeds 8192 tokens, vLLM silently truncates or rejects the request. This affected 26/500 MATH-500 traces at `max_tokens=4096` and 10/30 AIME24 traces at `max_tokens=4096`. Overflowed traces fall back to baseline answer (included in accuracy calculation, diluting gains).

6. **Sequential processing bottleneck.** Initial condition runs processed traces one at a time. Refactored to batched execution via vLLM's batch API, achieving ~17x speedup. This enabled the full condition sweep to complete within the session.

---

### Timeline (Approximate, UTC)

| Time       | Event                                                            |
|------------|------------------------------------------------------------------|
| ~14:03     | vLLM engine initialized for ablation run (model load 9.3s, total init 41.3s) |
| ~14:04     | Re-reasoning ablation begins: MATH-500 sweep (5 variants x 500) |
| ~14:20     | MATH-500 ablation complete, AIME24 ablation begins              |
| ~14:33     | AIME24 ablation complete, engine shutdown                        |
| Earlier    | C0 baseline generation (MATH-500, AIME24, HumanEval)            |
| Earlier    | Signal computation (EAT, ACR, commitment detection)              |
| Earlier    | Adversarial pilot (50 traces, 80% blast)                         |
| ~19:28     | C3 (commitment cut) MATH-500 complete                           |
| ~19:33     | C4 (anchor-preserve) MATH-500 complete                          |
| ~19:39     | C7 (step entropy) and C8 (BAEE) MATH-500 complete               |
| ~20:43     | C9 (SC@2) MATH-500 complete                                     |
| ~20:46     | C12 (no-anchor) MATH-500 complete                               |
| ~20:48-51  | C3/C4/C7/C8 AIME24 complete                                     |
| ~20:59     | C9 AIME24 complete                                               |
| ~21:01-21  | C3/C4/C7/C8/C9/C12 HumanEval complete (all 0.0%)               |
| ~22:27     | C13 (BTLA) AIME24 complete                                      |
| ~22:27     | C14 (OURS+BTLA) AIME24 complete                                 |
| ~22:46     | C13 MATH-500 initiated (results directory created, no summary -- may not have completed) |

---

### Condition Definitions Reference

| Code | Name             | Description                                                                 |
|------|------------------|-----------------------------------------------------------------------------|
| C0   | Baseline         | Original unmodified traces, answer extracted directly                       |
| C3   | Commitment cut   | Truncate trace at detected commitment point                                 |
| C4   | Anchor-preserve  | Prune post-commitment steps except the anchor (commitment) step, re-reason  |
| C7   | Step entropy     | Prune low-entropy post-commitment steps, re-reason with max_tokens=2048     |
| C8   | BAEE early exit  | Use ACR scores to exit reasoning early (forced answer at step boundary)      |
| C9   | SC@2             | Self-consistency with 2 samples (majority vote)                              |
| C12  | No-anchor        | Like C7 but without preserving the anchor step (global entropy pruning)      |
| C13  | BTLA             | Branch-then-look-ahead: BTLA baseline (no pruning, branching only)           |
| C14  | OURS+BTLA        | Our pruning method combined with BTLA continuation                           |

---

### Summary Verdict (Session 1 - SUPERSEDED)

~~The session produced one decisive result: **re-reasoning is the active ingredient, not pruning**.~~ This conclusion was based on a degraded baseline (max_model_len=8192 truncated 8% MATH-500 and 50% AIME24). Session 2 (max_model_len=16384) showed the sign flip disappears at proper baselines. The "re-reasoning" gain was actually recovering accuracy lost to context truncation, not improving reasoning.

The orthogonality failure (C14) and anchor preservation failure (C4 +0.2pp) remain valid negative results.
