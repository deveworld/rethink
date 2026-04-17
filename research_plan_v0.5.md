# Pruned Traces as Re-Reasoning Scaffolds: Why Continuation Budget Matters More Than Pruning Quality

## ⚠ NO-GO — 2026-04-17

**This research plan is invalidated.** The core finding (sign flip at max_tokens=1024-2048) was an artifact of running at max_model_len=8192, which truncated 8% of MATH-500 and 50% of AIME24 traces. At max_model_len=16384:

- Baseline improved: MATH 66.0→66.8%, AIME 46.7→**66.7%** (+20pp from truncation fix alone)
- C7-long (2048 tok): MATH **-1.2pp** (was +3.4pp), AIME **+0.0pp** (was +10.0pp)
- No variant produced positive gain on MATH-500
- The "re-reasoning" was recovering truncation damage, not improving reasoning

The plan below is retained as historical record. See EXPERIMENT_LOG.md for full analysis.

---

## Research Plan — v0.5 (2026-04-16) — HISTORICAL

### Revision notes (v0.4 → v0.5): THE PIVOT

The anchor-preserving trace denoising thesis from v0.4 failed empirically:
- C4 (anchor-preserve): +0.2pp MATH-500, +0.0pp AIME24. Commitment gate fires on only 52% of MATH traces; net effect is negligible.
- C14 (ours + BTLA orthogonality): -13.3pp AIME24. The [SKIP] placeholders break BTLA continuation diversity rather than helping it.

But the re-reasoning ablation on C7 revealed a publishable finding:
- C7 (entropy pruning + re-reasoning): +3.4pp MATH-500 (p=0.003), +10.0-16.7pp AIME24.
- The make-or-break ablation (max_tokens sweep) proved that **re-reasoning budget is the active ingredient**, not pruning quality:

```
MATH-500: 256tok=-22.8pp -> 512=-2.6pp -> 1024=+2.6pp -> 2048=+3.4pp -> 4096=+1.6pp
AIME24:   256tok=-16.7pp -> 512=-3.3pp -> 1024=+13.3pp -> 2048=+10.0pp -> 4096=+6.7pp
```

**The critical insight**: Both Step Entropy and we close `</think>` before continuation. The difference is purely continuation budget: Step Entropy effectively limits output to answer-length tokens, forcing answer extraction from the pruned trace. We allow 1024-2048 tokens, and the model uses this budget to re-reason from the scaffold before answering. Same pruning, same `</think>` closure, opposite sign — driven entirely by max_tokens.

**What changed in v0.5**:
1. Primary claim pivoted from "anchor preservation" to "re-reasoning scaffolds."
2. Conditions simplified: dropped C1a/C1b, C2, C4 variants, C5a/C5b, C10, C11, C12, C15, C16.
3. Core conditions: C0, C7-extract, C7-scaffold, C7-scaffold-long, C9, C6, C13.
4. Go/No-Go rewritten around the sign-flip finding.
5. Paper structure rewritten around the continuation-budget mechanism.
6. Anchor preservation retained as a negative result section, not primary claim.
7. Target venue: NeurIPS 2026 workshop.

---

## 1. Core Thesis (rewritten)

Entropy-based trace pruning combined with sufficient continuation budget produces accuracy gains on reasoning benchmarks. The pruned trace acts as a **compressed reasoning scaffold** that guides the model to re-derive the answer, not as a cleaned trace from which the answer should be directly extracted.

**The sign-flip finding**: at 256 continuation tokens (answer extraction regime), entropy pruning causes -22.8pp on MATH-500 and -16.7pp on AIME24. At 1024-2048 tokens (re-reasoning regime), the same pruning produces +2.6 to +3.4pp on MATH-500 and +10.0 to +13.3pp on AIME24. The critical mechanism is continuation budget, not pruning quality.

**Central claim**: what matters is not how well you prune the trace, but how much continuation budget you give the model after pruning. With short continuation (answer extraction): the model is trapped by the corrupted trace and regresses. With sufficient continuation (re-reasoning): the model re-derives from the pruned scaffold and outperforms the full unpruned trace. Both use the same `</think>` closure — the active ingredient is max_tokens.

**Cost**: approximately 1.5-2.0x a single generation (pruning pass + re-reasoning pass). This places the method in the under-explored 1.5-2.0x regime between single-pass efficiency work (<=1.0x) and multi-sample methods (2.0x+).

### 1.1 Method position on the cost-accuracy frontier

```
Cost (x single generation)    Method                         Expected/Observed gain
----------------------------  -----------------------------  ----------------------
1.0x (no post-processing)     Baseline                        0
1.0x (in-generation budget)   BAEE / early exit               +1.2 to +1.8 (calibrated)
1.0x (trace pruning only)     Step Entropy (extract mode)     -6.66pp AIME24 (published)
1.5-2.0x                      OURS (prune + re-reason)        +3.4pp MATH (observed, p=0.003)
                                                              +10.0pp AIME24 (observed)
2.0x                          SC@2                            +4.2pp MATH (observed)
51-241x                       BTLA multi-cut-point            +10-13pp AIME24 (published)
```

### 1.2 Differentiation from Step Entropy (the key comparison)

| Aspect | Step Entropy | Ours |
|---|---|---|
| Pruning | Global entropy ranking, [SKIP] replacement | EAT-based entropy pruning (a proxy for Step Entropy's step-internal entropy, using boundary-level EAT from vLLM logprobs rather than token-level entropy sums) |
| After pruning | Append `</think>\n\n`, extract answer | Continue reasoning with 1024-2048 token budget |
| MATH-500 | Gains at easy-medium, regression at hard | +3.4pp overall (p=0.003) |
| AIME24 | -6.66pp (published, static 80% pruning) | +10.0 to +13.3pp |
| Mechanism | Denoised trace -> answer extraction | Pruned scaffold -> re-derivation |
| Code evidence | Repo line 52: `</think>\n\n` appended | No `</think>` closure; native continuation |

The identical pruning step with opposite post-pruning protocols produces opposite-sign results. This is the paper.

### 1.3 Differentiation from other relatives

| Relative | Cost | Mechanism | Our difference |
|---|---|---|---|
| **BAEE** | 1.0x (3.1-5.0x total tokens) | Early exit at PSC-detected commitment | We let trace complete, prune post-hoc, then re-reason from scaffold |
| **BTLA** | 51-241x | Raw cumulative prefix continuations + mode vote | We prune the prefix and use one continuation; 25-120x cheaper |
| **SC@2** | 2.0x | Two independent samples, majority vote | We re-use the existing trace as a scaffold; different error axis |
| **Illusion of Insight** | 2.0x | Fresh second pass with reconsideration cue | We edit the existing trace, not re-run; scaffold, not cue |
| **Think Clearly** | 1.0x | KV-cache eviction with summary probe | We operate at text level (black-box friendly); no KV surgery |

---

## 2. What Deep Research Confirmed

Sections 2.1-2.8 from v0.4 remain valid but are now reframed: the noise problem exists and is quantitatively large, but the solution is re-reasoning from a pruned scaffold, not answer extraction from a denoised trace.

### 2.1 The noise problem is quantitatively large

- **Answer-inclusive error rate** (Mirroring the Mind, LLM-judge): 15-55% of wrong answers on Qwen3 MHQA contain the correct answer in-trace.
- **Post-commitment fraction** (BAEE): MATH-500 52-75%, GPQA-Diamond 61-67%, HumanEval 85-88%.
- **Empirical recovery** (BAEE early exit): +1.2pp (8B-Think) / +1.8pp (32B-Think) in calibrated setting; +5.8pp/+4.4pp in aggressive offline (theta=0.625).
- **Flip decomposition** (When More Thinking Hurts, R1-32B AIME): at 16K tokens, 88.3% of flips are harmful. 67.5% genuine overthinking, 20% exploration-then-error, 12.5% degradation.

**Reframed implication**: the noise is real, but removing it is not sufficient — the model needs budget to re-derive after the noise is removed. Extraction from the denoised trace fails because the self-reinforcement attractor (BAEE: 30% random token replacement only shifts 2.8-9.3pp) makes the model cling to whatever reasoning is present, even if corrupted by pruning artifacts.

### 2.2 Late tokens default to harm; self-reinforcement resists correction

- Spontaneous "aha" shifts are rare (6.31%, Illusion of Insight) and usually unhelpful.
- Self-reinforcement attractor is real: revision rate <10% on QwQ/R1/LIMO; 30% random token replacement shifts only 2.8-9.3pp (BAEE). This explains why extraction fails — the model cannot escape the pruned trace's commitments without re-reasoning budget.
- Step Entropy mask-ratio sweep: low-entropy pruning preserves accuracy through 80% masking; random degrades at 40%. Confirms signal quality matters for the scaffold.
- **No prior work tests the extraction-vs-continuation distinction** on entropy-pruned traces. This is our contribution.

### 2.3 Raw budget increase does not help; scaffold does

- s1 "Wait injection" at ~1.2x budget: -1.6pp MATH-500, -20pp AIME24. DEER TCC: improvements come from shorter budgets.
- The scaffold (pruned trace) is what makes continuation productive, not raw additional tokens.

### 2.4 Implementation-critical findings

- **Placeholder**: [SKIP] > [MASK]/deletion at 80%+ compression (Step Entropy ablation). Keep [SKIP].
- **Pass-2 prompt**: BAEE suffix ablation shows forced extraction 39-94pp below free continuation. Step Entropy appends `</think>\n\n` (extraction mode). Our method: NO `</think>` closure (re-reasoning mode). This is the critical difference.
- **Re-reasoning behavior**: the model re-reasons from the scaffold rather than directly answering. This IS the mechanism.
- **BTLA context** (for C13 baseline): 54-240 cut points, 51-241 main-model calls, +10-13pp AIME24 at 51-241x cost.

---

## 3. Method (rewritten)

### 3.1 Pipeline

```
INPUT: question Q, thinking model M

Pass 1 — generate full trace
  1. Let R = M(Q) produce full reasoning trace T and baseline answer A_0.
  2. Save T and per-token logprobs via vLLM.

Pruning — global entropy ranking (Step Entropy style)
  3. Segment T into steps s_1, ..., s_n by \n\n delimiters.
  4. Compute EAT_i = average token entropy per step for each s_i
     using vLLM logprobs.
  5. Globally rank all steps by EAT_i.
  6. Replace bottom-kappa fraction (default kappa=0.5) with [SKIP]
     placeholders, preserving original step order.
  7. Assemble pruned trace T' = concat of retained steps + [SKIP].

Pass 2 — re-reasoning continuation (NOT short answer extraction)
  8. Prompt M with: [Q] + <think> T' </think>
     (both Step Entropy and we close </think> identically.)
     Do NOT use any extraction phrase ("Final answer:", etc.).
  9. Set max_tokens = 1024-2048 (THE active ingredient).
     CRITICAL FINDING: Step Entropy effectively limits continuation
     to answer-length output (~tens of tokens). We allow 1024-2048
     tokens. The model, given room after </think>, generates what
     appears to be reasoning + answer (not just a short answer).
     This re-reasoning from the pruned scaffold is what produces
     gains. The difference from Step Entropy is purely max_tokens,
     not whether </think> is closed.
 10. Extract answer from pass-2 output (last \boxed{} for math,
     code block for HumanEval). If no parseable answer, fall back
     to A_0.

Cost: ~1.5-2.0x single generation (pass 1 + pruning + pass 2).
```

### 3.2 Why this works: the scaffold mechanism

The pruned trace serves three functions: (1) **compressed context** — key reasoning steps provide a partial derivation to build on, (2) **commitment breaking** — removing low-entropy (high-confidence, potentially wrong) steps disrupts the self-reinforcement attractor, (3) **re-derivation cue** — [SKIP] placeholders signal gaps the model fills by re-reasoning.

The extraction-vs-continuation distinction: both Step Entropy and our method close `</think>` before continuation. With a short max_tokens budget (~tens of tokens), the model can only extract an answer from the (corrupted) pruned trace. With a longer budget (1024-2048 tokens), the model re-derives from the scaffold, generating new reasoning that corrects errors.

### 3.3 Key difference from Step Entropy (code-level)

Both Step Entropy and our method close `</think>` identically — the difference is purely in **continuation budget (max_tokens)**. Step Entropy effectively limits post-`</think>` output to answer-length tokens (~tens of tokens), which forces answer extraction from the pruned trace. Our approach allows 1024-2048 tokens, giving the model room to re-reason from the scaffold. This single parameter difference — short vs long max_tokens — flips the sign of the intervention from negative to positive on both MATH-500 and AIME24.

### 3.4 Why anchor preservation failed (negative result)

C4 failed for two reasons: (1) commitment detection fires on only 52% of MATH traces (43% AIME) — on the rest, it is a no-op; (2) anchor rules are too conservative, producing minimal compression. C7's global entropy pruning outperforms because it prunes more aggressively without an unreliable commitment gate. Lesson: prune broadly by entropy and let re-reasoning fill the gaps.

---

## 4. Experimental Results

### 4.1 Setup

- **Model**: DeepSeek-R1-Distill-Qwen-32B via vLLM v0.19.0.
- **Hardware**: Single GPU, fp8_e5m2 KV cache, max_model_len=8192 (truncated ~8% of traces; to be rerun at 32768).
- **Benchmarks**: MATH-500 (primary), AIME24 (secondary, 30 problems).
- **Baseline (C0)**: 66.0% MATH-500, 46.7% AIME24. Below expected ~90% for this model due to max_model_len=8192 truncation. All results are relative gains.
- **Pruning**: global entropy ranking, kappa=0.5, [SKIP] replacement.

### 4.2 The re-reasoning ablation (THE key result)

Same pruning applied to all conditions. Only difference: max_tokens for pass 2. **Overflow handling**: prompts exceeding max_model_len=8192 fall back to the C0 baseline answer (included in accuracy calculation, diluting gains). This affects 0-2 traces at 1024-2048, and 10-26 traces at 4096 — explaining the 4096 performance drop.

**MATH-500:**

| Condition | max_tokens | Accuracy | Gain vs C0 | Repair | Damage | Net | Avg tokens |
|---|---|---|---|---|---|---|---|
| C7-extract (Step Entropy style) | 256 | 43.2% | -22.8pp | 11 | 125 | -114 | 190 |
| C7-short | 512 | 63.4% | -2.6pp | 18 | 31 | -13 | 252 |
| C7-medium | 1024 | 68.6% | +2.6pp | 23 | 10 | +13 | 271 |
| C7-long (our approach) | 2048 | 69.4% | +3.4pp | 26 | 9 | +17 | 283 |
| C7-full | 4096 | 67.6% | +1.6pp | 17 | 9 | +8 | 279 |

**AIME24:**

| Condition | max_tokens | Accuracy | Gain vs C0 | Repair | Damage | Net | Avg tokens |
|---|---|---|---|---|---|---|---|
| C7-extract (Step Entropy style) | 256 | 30.0% | -16.7pp | 2 | 7 | -5 | 190 |
| C7-short | 512 | 43.3% | -3.3pp | 4 | 5 | -1 | 334 |
| C7-medium | 1024 | 60.0% | +13.3pp | 4 | 0 | +4 | 452 |
| C7-long (our approach) | 2048 | 56.7% | +10.0pp | 3 | 0 | +3 | 601 |
| C7-full | 4096 | 53.3% | +6.7pp | 2 | 0 | +2 | 666 |

**Key observations:**

1. **Sign flip between 512 and 1024 tokens on both benchmarks.** This is the paper's central finding. At 256 tokens (extraction), the method catastrophically fails (-22.8pp MATH, -16.7pp AIME). At 1024+ tokens (re-reasoning), it succeeds (+2.6pp MATH, +13.3pp AIME).

2. **Damage drops to zero on AIME24 at 1024+ tokens.** The re-reasoning regime repairs without damaging — the scaffold prevents the model from making new errors while allowing it to correct old ones.

3. **Sweet spot around 1024-2048 tokens.** Beyond 2048, gains diminish (MATH: +1.6pp at 4096 vs +3.4pp at 2048; AIME: +6.7pp at 4096 vs +10.0pp at 2048). The model may over-reason at very high budgets, partially reproducing the original trace's errors.

4. **MATH-500 gain is statistically significant.** +3.4pp at p=0.003 (500 problems). AIME24 gains are large but underpowered (30 problems).

### 4.3 Comparison with baselines (from v0.4 initial run + ablation)

| Condition | MATH-500 | AIME24 | Cost | Notes |
|---|---|---|---|---|
| C0 baseline | 66.0% | 46.7% | 1.0x | Reference |
| C4 anchor-preserve | +0.2pp | +0.0pp | ~1.5x | Failed: commitment gate too unreliable |
| C7-extract (Step Entropy) | -22.8pp | -16.7pp | ~1.2x | Negative control: extraction mode |
| C7-scaffold (ours, 1024) | +2.6pp | +13.3pp | ~1.5x | Our method, lower budget |
| C7-scaffold-long (ours, 2048) | +3.4pp | +10.0pp | ~1.7x | Our method, recommended setting |
| C9 SC@2 | +4.2pp | — | 2.0x | Cost-matched baseline (MATH only so far) |
| C3 commitment-cut | -2.0pp | — | ~1.2x | Tail removal alone hurts |
| C8 BAEE early-exit | -32.0pp | — | ~1.0x | Catastrophic; ACR unreliable |
| C14 ours + BTLA | — | -13.3pp | ~50x | [SKIP] breaks BTLA diversity |

### 4.4 Failure analysis (negative results)

**C4**: commitment detector fires 52% of MATH; anchor rules retain too much; result +0.2pp (no-op).
**C14**: [SKIP] disrupts BTLA continuation diversity; result -13.3pp AIME24.
**Lesson**: the scaffold mechanism is fundamentally single-pass, not a cleaned input for multi-prefix voting.

---

## 5. Conditions (simplified for pivoted paper)

```
C0    BASELINE                     Full trace -> answer. Reference.

C7-extract  STEP ENTROPY STYLE     Entropy pruning + </think> closure +
            (negative control)     short continuation. max_tokens=256.
                                   Replicates Step Entropy's protocol.
                                   Expected: negative (observed -22.8pp MATH,
                                   -16.7pp AIME).

C7-scaffold  OURS (1024)           Entropy pruning + </think> closure +
                                   long continuation. max_tokens=1024.
                                   Same closure as C7-extract; difference
                                   is purely max_tokens budget.
                                   Observed: +2.6pp MATH, +13.3pp AIME.

C7-scaffold-long  OURS (2048)     Same as C7-scaffold with max_tokens=2048.
                                   Our recommended setting.
                                   Observed: +3.4pp MATH (p=0.003),
                                   +10.0pp AIME.

C9    SC@2                         Two independent full generations,
                                   majority vote. Cost-matched (2.0x)
                                   variance-reduction baseline.
                                   Observed: +4.2pp MATH.

C6    RANDOM PRUNE                 Randomly remove 50% of steps + same
                                   re-reasoning protocol (max_tokens=2048).
                                   Control: is entropy signal needed, or
                                   does any pruning + re-reasoning work?

C13   BTLA-STYLE REIMPL.          BTLA-style reimplementation: 32-marker
                                   segmentation, sampled cumulative prefix
                                   continuations, mode vote. Cap at 30
                                   completions. Expensive baseline for
                                   frontier comparison.
```

**Minimum viable experiment**: C0, C7-extract, C7-scaffold, C7-scaffold-long, C9, C6 x {MATH-500, AIME24} x DeepSeek-R1-Distill-Qwen-32B = 12 cells. C13 on AIME24 only (compute-constrained) = 1 cell. Total: 13 cells.

**Stretch**: additional max_tokens points (512, 4096); anchor guard rails ablation (protect s_1); GPQA Diamond; HumanEval (pending fix); second model (14B or 7B).

---

## 6. Paper Structure

**Title**: "Pruned Traces as Re-Reasoning Scaffolds: Why Continuation Budget Matters More Than Pruning Quality"

**Target venue**: NeurIPS 2026 workshop

### 6.1 Outline

1. **Introduction**: noise problem is documented (15-55% overwrite, 88% harmful late flips). We show the critical variable is not pruning quality but what happens after pruning. The sign flip from extraction (-22.8pp) to re-reasoning (+3.4pp) is the core finding.
2. **Related Work**: Step Entropy (closest), BAEE, BTLA, Illusion of Insight, Think Clearly. Reframe v0.4 literature around scaffold mechanism.
3. **Method**: two-pass pipeline. Critical detail: no `</think>` closure before continuation.
4. **Why This Is Not Step Entropy**: dedicated section with code-level evidence (repo line 52) and head-to-head table.
5. **Results**: (a) sign-flip figure (Figure 1), (b) baselines comparison, (c) repair-damage decomposition, (d) p=0.003 on MATH-500.
6. **Negative Results**: C4 failure (+0.2pp, commitment detection 52%), C14 failure (-13.3pp, [SKIP] breaks BTLA diversity). Scaffold mechanism is fundamentally single-pass.
7. **Discussion**: "just increased max_tokens" defense (s1 Wait injection is negative), sweet spot at 1024-2048, implications for trace compression literature.
8. **Limitations**: AIME24 underpowered (30 problems), depressed baseline (max_model_len=8192), single model, HumanEval pending, no theory for sweet spot.

---

## 7. Go / No-Go (rewritten)

### 7.1 GO conditions

1. **ACHIEVED**: C7-scaffold > C0 by >=2pp on >=1 benchmark. Observed: +3.4pp MATH-500 (p=0.003).
2. **ACHIEVED**: Sign flip from extraction to re-reasoning demonstrated on >=1 benchmark. Observed on both MATH-500 and AIME24.
3. **Stretch**: C7-scaffold comparable to SC@2 at similar or lower cost. Current: +3.4pp vs +4.2pp at ~1.7x vs 2.0x cost. Plausible.

**Verdict: GO. The paper is viable.**

### 7.2 Remaining risks to paper viability

1. **"Just increased max_tokens" objection**: defense requires showing that raw budget increase (without pruning) does not help. s1 "Wait injection" literature supports this (-1.6pp MATH, -20pp AIME at 1.2x). Empirical C16-style control would strengthen the defense but is not strictly necessary given published evidence.
2. **AIME24 is underpowered**: 30 problems, large effect size but no reliable p-value. MATH-500 is the primary claim (p=0.003). AIME24 is presented as suggestive.
3. **max_model_len=8192 baseline**: depressed baseline (66.0% vs expected ~90%) means gains may not transfer to properly configured baselines. The 32768 rerun is necessary.

### 7.3 KILL condition

If the max_model_len=32768 rerun shows the sign flip disappears (extraction and continuation produce similar results), the finding is an artifact of truncation. Kill the paper.

---

## 8. Risks and Mitigations (rewritten)

| Rank | Risk | Severity | Mitigation |
|---|---|---|---|
| **1** | "You just increased max_tokens" — novelty questioned | **High** | The sign flip from -22.8pp to +3.4pp IS the finding. s1 Wait injection shows raw budget increase hurts. The scaffold makes continuation productive. |
| **2** | max_model_len=8192 truncation invalidates results | **High** | Rerun at max_model_len=32768. If sign flip persists, results are robust. If not, kill. |
| **3** | AIME24 underpowered (30 problems) | **Medium** | MATH-500 is primary (p=0.003). AIME24 is suggestive. Add AIME 2025 as held-out validation if possible. |
| **4** | Single model, single configuration | **Medium** | Rerun on 14B or 7B for generalization. If compute permits, Gemma 4 31B. |
| **5** | Random pruning + re-reasoning works equally well (C6) | **Medium** | If C6 matches C7-scaffold, the story shifts from "entropy scaffolds" to "any compression + re-reasoning." Still publishable but weaker. Step Entropy's mask-ratio sweep (random degrades at 40%) suggests entropy signal matters. |
| **6** | HumanEval evaluation pipeline bug | **Low-Medium** | Fix code execution sandbox. If HumanEval cannot be evaluated, drop code claims entirely. |
| **7** | Reviewer demands theoretical explanation | **Low-Medium** | Workshop paper can be empirical. Offer intuition: pruning breaks attractor, budget enables re-derivation, sweet spot = enough to re-derive but not enough to reproduce full original trace. |
| **8** | SC@2 strictly dominates at same cost | **Low** | Different mechanism (variance reduction vs scaffold re-derivation). Argue orthogonality. If SC@2 clearly dominates, frame as "understanding why re-reasoning helps" contribution. |

---

## 9. Remaining Experiments Needed

### 9.1 Must-have (for minimum viable paper)

1. **max_model_len=32768 rerun**: full re-reasoning ablation (C7-extract, C7-scaffold, C7-scaffold-long) on MATH-500 and AIME24 with proper baseline. This is the most critical remaining experiment — if the sign flip disappears at proper baseline, kill the paper.

2. **C6 random prune control**: random 50% step removal + same re-reasoning protocol (max_tokens=2048). Tests whether entropy signal matters or any compression suffices. Run on MATH-500 and AIME24.

3. **SC@2 on AIME24**: complete the SC@2 baseline on both benchmarks for the comparison table.

4. **Multiple seeds for variance estimation**: re-reasoning ablation at 1024 and 2048 tokens with 3-5 different random seeds (for the pruning step) to estimate variance. Particularly important for AIME24 given small N.

### 9.2 Important (strengthen the paper)

5. **HumanEval code execution fix**: resolve the evaluation pipeline bug. Run C7-scaffold on HumanEval for cross-domain evidence.

6. **Anchor guard rails ablation**: test whether protecting step s_1 (first-step framing) during entropy pruning improves C7-scaffold. If yes, anchors have marginal value as guard rails even though they failed as the primary mechanism.

7. **C13 BTLA-style on AIME24**: provide the expensive baseline for frontier comparison. One benchmark is sufficient given compute constraints.

8. **Per-difficulty stratification on MATH-500**: break down gains by MATH difficulty level (1-5). Key defense against "only works on easy problems" criticism.

### 9.3 Stretch (would strengthen but not required)

9. **AIME 2025 held-out**: 30 new problems, addresses overfitting concern.
10. **Second model** (14B or 7B): generalization. 7B enables direct Step Entropy comparison.
11. **Pruning ratio sweep**: kappa = 0.3/0.5/0.7 at fixed max_tokens=2048.
12. **GPQA Diamond**: science reasoning generalization.
13. **Long-CoT control (C16)**: 1.5-2.0x budget without pruning. s1 literature suggests negative, but own control is stronger.

---

## 10. Revised Timeline

### 10.1 One-week plan

```
Day 0  Fix max_model_len to 32768. Verify no truncation.
       Regenerate C0 baselines on MATH-500 and AIME24.
       Verify baseline is in expected range (32B MATH-500 ~82-86%).

Day 1  Rerun full re-reasoning ablation (C7-extract through C7-full)
       on MATH-500 and AIME24 with corrected baseline.
       GO/NO-GO: does the sign flip persist at proper baseline?
       If NO: kill the paper.
       If YES: proceed.

Day 2  Run C6 random prune + re-reasoning on MATH-500 and AIME24.
       Run SC@2 (C9) on AIME24 (MATH-500 already done).
       Run C7-scaffold with 3 random seeds for variance estimation.

Day 3  Per-difficulty stratification analysis on MATH-500.
       Anchor guard rails ablation (protect s_1 during entropy pruning).
       Fix HumanEval evaluation pipeline if possible.

Day 4  C13 BTLA-style on AIME24 (most complex; budget half day).
       HumanEval C7-scaffold run if pipeline is fixed.

Day 5  Analysis and figure generation:
       - Figure 1: max_tokens sweep (the sign-flip figure)
       - Figure 2: repair-damage decomposition by budget
       - Table 1: condition comparison
       - Table 2: per-difficulty breakdown
       Begin paper draft.

Day 6  Paper writing. Negative results section (C4, C14 failures).
       Discussion of "just increased max_tokens" objection.

Day 7  Paper revision and submission preparation.
```

### 10.2 Stretch days 8-10

Second model, AIME 2025 held-out, GPQA Diamond, pruning ratio sweep, C16 long-CoT control.

**Cut-lines** (in order): second model > GPQA > AIME 2025 > pruning sweep > HumanEval (if unfixable) > C13 (cite published numbers instead).

---

## 11. Open Decisions

### 11.1 Resolved

| Decision | Resolution | Evidence |
|---|---|---|
| Primary claim | **Re-reasoning scaffolds, not anchor preservation** | C4 +0.2pp vs C7-scaffold +3.4pp |
| Post-pruning protocol | **No `</think>` closure; native continuation** | Sign flip: extraction -22.8pp vs continuation +3.4pp |
| Pruning method | **Global entropy ranking (Step Entropy style)** | C7 outperforms C4; entropy > anchors |
| Optimal continuation budget | **1024-2048 tokens** | Ablation: sweet spot at 1024-2048 |
| Placeholder | **[SKIP]** | Step Entropy ablation; established convention |
| Paper framing | **"Extraction vs continuation: the sign flip"** | Ablation data |
| C4 status | **Negative result section** | +0.2pp, commitment detection 52% |
| C14 status | **Negative result section** | -13.3pp AIME24, [SKIP] breaks BTLA |
| C8 status | **Dropped** | -32.0pp, ACR unreliable |
| Cost claim | **1.5-2.0x** | Pass 1 + pruning + pass 2 with 1024-2048 tokens |
| Target venue | **NeurIPS 2026 workshop** | Workshop scope matches single-finding paper |

### 11.2 Still open

| Decision | Options | Decide when |
|---|---|---|
| max_model_len=32768 baseline validity | Sign flip persists or disappears | Day 1 rerun |
| Random prune equivalence | Entropy signal matters or any compression works | Day 2 C6 result |
| Anchor guard rails value | Protect s_1 helps or not | Day 3 ablation |
| HumanEval inclusion | Pipeline fixed or dropped | Day 3 |
| Pruning ratio (kappa) | 0.3 / 0.5 / 0.7 — sensitivity | Stretch |
| Second model | 14B / 7B / Gemma 4 31B | Stretch |
| AIME 2025 held-out | Available and run or not | Stretch |

---

## 12. Non-goals

- **KV-level cache surgery** (Think Clearly, DynTS, R-KV).
- **Training / fine-tuning** (TokenSkip, CoT-Valve, R1-Compress, ASCoT, SPOT, APR).
- **Multi-trace / SC at large N.**
- **Closed-model experiments** (o1, Claude, Gemini API).
- **Agentic / tool-use reasoning.**
- **New benchmark construction.**
- **Theoretical guarantees.** The scaffold intuition is empirical, not a theorem.
- **Anchor preservation as primary claim** (failed; retained as negative result only).
- **BTLA orthogonality as primary claim** (failed; C14 -13.3pp AIME24).

---

## 13. Day 0 Checklist (revised)

1. **Fix max_model_len**: set to 32768 for DeepSeek-R1-Distill-Qwen-32B. Verify no truncation on MATH-500 and AIME24 traces.
2. **Regenerate C0 baselines**: must be in expected range (32B MATH-500 ~82-86%) before any conditions are run.
3. **Verify vLLM logprobs**: per-token logprobs for EAT computation. Already confirmed working in v0.4 run.
4. **Benchmark data**: MATH-500, AIME24 JSONs verified. AIME 2025 if available for stretch.
5. **Experiment tracking**: CSV + JSON per (condition, benchmark, seed, question). Track pass-2 token counts.
6. **Code cleanup**: extract re-reasoning ablation script as reusable module. Parameterize max_tokens.
7. **Paper template**: NeurIPS 2026 workshop LaTeX template.

---

## 14. The Publishable Story (summary)

**One-sentence pitch**: Entropy-pruned reasoning traces are not denoised outputs for answer extraction — they are re-reasoning scaffolds, and the critical variable is continuation budget, not pruning quality.

**Three-sentence abstract**: We show that entropy-based trace pruning produces opposite-sign results depending on the post-pruning continuation budget. Both protocols close `</think>` identically; with a short budget (~tens of tokens, Step Entropy style) the model can only extract an answer, causing -22.8pp regression on MATH-500; with 1024-2048 tokens the model re-reasons from the scaffold, producing +3.4pp gain (p=0.003). The sign flip demonstrates that pruned traces function as compressed scaffolds for re-derivation, not as denoised outputs — reframing the trace compression literature from output quality to continuation budget.

**Key figures**: (1) sign-flip plot — max_tokens vs accuracy gain, two curves crossing zero at ~512-1024; (2) repair-damage bars — damage dominates at low budget, drops to zero at 1024+ on AIME24.

**Novelty claim**: no prior work tests extraction-vs-continuation on entropy-pruned traces. This single parameter choice (short vs long max_tokens for post-`</think>` continuation) determines whether trace pruning helps or hurts.

---

## Appendix A: Retained Context from v0.4

### A.1 Key literature references (from v0.4 sections 2.1-2.8)

- **Step Entropy** (Making Slow Thinking Faster): closest relative. Published AIME24 regression (-6.66pp at 80% pruning). Our work explains this: caused by extraction protocol, not pruning.
- **BAEE** (Detection-Extraction Gap): suffix ablation shows forced extraction 39-94pp below free continuation. Supports our finding.
- **BTLA** (Beyond the Last Answer): 51-241x cost, +10-13pp AIME24. Frontier comparison via C13.
- **s1 Wait injection**: -1.6pp MATH, -20pp AIME at 1.2x budget. Raw budget increase without scaffold does not help.
- **When More Thinking Hurts**: 88.3% of late flips are harmful. Motivates trace pruning.
- **Illusion of Insight**: +8.41pp MATH-500 via reconsideration cue. Different mechanism (fresh restart vs scaffold).

### A.2 Conditions dropped from v0.4

| Dropped | Reason |
|---|---|
| C1a/C1b oracles | Story is about continuation mechanism, not pruning quality |
| C2 attention-topk | White-box only; not relevant to scaffold story |
| C4, C4a/C4b anchor-preserve | Failed (+0.2pp); negative result only |
| C5a/C5b self-summary | Not relevant to scaffold story |
| C10 SC@2 + ours | C14 orthogonality failed; combination unlikely to work |
| C11/C12 ablations | Ablations of a failed method |
| C14 ours + BTLA | Failed (-13.3pp); negative result only |
| C15 adaptive | Depends on failed C4 |
| C16 long-CoT-matched | Cite s1 literature instead |
