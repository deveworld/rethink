#!/bin/bash
# Resume from adversarial pilot (C0 traces for all 3 benchmarks already exist)
set -euo pipefail

MODEL="${1:-/workspace/models/DeepSeek-R1-Distill-Qwen-32B}"
SIGNALS="results/signals"

echo "[$(date +%H:%M)] Adversarial pilot..."
uv run python scripts/adversarial_pilot.py --model "$MODEL" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] DAY 2: Computing ACR+EAT signals (vLLM logprobs)..."
uv run python scripts/day2_compute_signals.py \
    --model "$MODEL" --benchmarks math500 aime24 humaneval \
    --max-model-len 16384 --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] GO/NO-GO #1: C3, C4 on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C3 C4 --benchmarks math500 --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "========== GO/NO-GO #1 =========="
cat results/conditions/C4/math500/summary.json 2>/dev/null
echo ""
read -t 10 || true

echo ""
echo "[$(date +%H:%M)] All cheap conditions..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C3 C4 C7 C8 C9 C12 \
    --benchmarks math500 aime24 humaneval --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C13 BTLA..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C13 --benchmarks aime24 math500 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] C14 OURS+BTLA..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" --conditions C14 --benchmarks aime24 math500 \
    --signals-dir "$SIGNALS" --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] Analysis..."
uv run python scripts/analyze_results.py

echo ""
echo "===== DONE $(date) ====="
