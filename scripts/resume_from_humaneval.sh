#!/bin/bash
# Resume experiment from HumanEval C0 generation (MATH-500 + AIME24 already done)
set -euo pipefail

MODEL="${1:-/workspace/models/DeepSeek-R1-Distill-Qwen-32B}"
SIGNALS="results/signals"

echo "[$(date +%H:%M)] Generating HumanEval C0 traces..."
uv run python scripts/day1_generate.py \
    --model "$MODEL" \
    --benchmarks humaneval \
    --max-model-len 8192 \
    --gpu-mem-util 0.95 \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] DAY 1+: Adversarial pilot (pass-2 robustness)..."
uv run python scripts/adversarial_pilot.py \
    --model "$MODEL" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] DAY 2: Computing ACR signals (--skip-eat)..."
uv run python scripts/day2_compute_signals.py \
    --model "$MODEL" \
    --benchmarks math500 aime24 humaneval \
    \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] GO/NO-GO #1: C3, C4 on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C3 C4 \
    --benchmarks math500 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "========================================="
echo "  GO/NO-GO #1 RESULTS"
cat results/conditions/C4/math500/summary.json 2>/dev/null || echo "  C4 summary not found"
echo ""
echo "========================================="
read -t 10 || true

echo ""
echo "[$(date +%H:%M)] Running all cheap conditions..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C3 C4 C7 C8 C9 C12 \
    --benchmarks math500 aime24 humaneval \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C13 BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C13 \
    --benchmarks aime24 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C13 BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C13 \
    --benchmarks math500 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C14 OURS+BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C14 \
    --benchmarks aime24 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C14 OURS+BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C14 \
    --benchmarks math500 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] ANALYSIS..."
uv run python scripts/analyze_results.py

echo ""
echo "=============================================="
echo "  EXPERIMENT COMPLETE: $(date)"
echo "  GO/NO-GO #2: C14 vs C13"
echo "=============================================="
cat results/conditions/C13/aime24/summary.json 2>/dev/null
echo ""
cat results/conditions/C14/aime24/summary.json 2>/dev/null
echo ""
