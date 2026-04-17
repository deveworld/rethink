#!/bin/bash
# Resume from DAY 3 (signals already computed, batched reanswer)
set -euo pipefail

MODEL="${1:-/workspace/models/DeepSeek-R1-Distill-Qwen-32B}"
SIGNALS="results/signals"

echo "[$(date +%H:%M)] GO/NO-GO #1: C3, C4 on MATH-500 (batched)..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C3 C4 --benchmarks math500 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "========== GO/NO-GO #1 =========="
echo "C3:" && cat results/conditions/C3/math500/summary.json 2>/dev/null
echo ""
echo "C4:" && cat results/conditions/C4/math500/summary.json 2>/dev/null
echo ""
echo "========================================="
read -t 10 || true

echo ""
echo "[$(date +%H:%M)] All cheap conditions (batched)..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C3 C4 C7 C8 C9 C12 \
    --benchmarks math500 aime24 humaneval \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C13 BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C13 --benchmarks aime24 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C14 OURS+BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C14 --benchmarks aime24 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "========== GO/NO-GO #2 (AIME24) =========="
echo "C13:" && cat results/conditions/C13/aime24/summary.json 2>/dev/null
echo ""
echo "C14:" && cat results/conditions/C14/aime24/summary.json 2>/dev/null
echo "========================================="

echo ""
echo "[$(date +%H:%M)] C13 BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C13 --benchmarks math500 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C14 OURS+BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C14 --benchmarks math500 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] Analysis..."
uv run python scripts/analyze_results.py

echo ""
echo "===== EXPERIMENT COMPLETE $(date) ====="
