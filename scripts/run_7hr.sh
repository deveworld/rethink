#!/bin/bash
# 7-hour go/no-go experiment on RTX Pro 6000
# Usage: bash scripts/run_7hr.sh /path/to/model
set -euo pipefail

MODEL="${1:-/workspace/models/DeepSeek-R1-Distill-Qwen-32B}"
RESULTS="results"
SIGNALS="$RESULTS/signals"
TRACES="$RESULTS/traces"
CONDITIONS="$RESULTS/conditions"

echo "=============================================="
echo "  ReThink 7-Hour Go/No-Go Experiment"
echo "  Model: $MODEL"
echo "  Start: $(date)"
echo "=============================================="

# ── Hour 0: Day 1 — Generate C0 traces ──
echo ""
echo "[$(date +%H:%M)] DAY 1: Generating C0 traces..."
uv run python scripts/day1_generate.py \
    --model "$MODEL" \
    --benchmarks math500 aime24 humaneval \
    --max-model-len 8192 \
    --gpu-mem-util 0.95 \
    --tensor-parallel 1

# ── Hour ~1: Day 2 — Compute ACR signals (skip EAT) ──
echo ""
echo "[$(date +%H:%M)] DAY 2: Computing ACR signals (--skip-eat)..."
uv run python scripts/day2_compute_signals.py \
    --model "$MODEL" \
    --benchmarks math500 aime24 humaneval \
    --skip-eat \
    --tensor-parallel 1

# ── Hour ~1.5: GO/NO-GO #1 — C3, C4 on MATH-500 ──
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
echo "  GO/NO-GO #1 RESULTS (MATH-500)"
cat "$CONDITIONS/C4/math500/summary.json" 2>/dev/null || echo "  C4 summary not found"
echo ""
echo "========================================="
echo "  Review C4 gain. If negative, consider stopping."
echo "  Press Enter to continue, or Ctrl+C to abort."
echo "========================================="
# Auto-continue after 10 seconds for unattended runs
read -t 10 || true

# ── Hour ~2: All cheap conditions on all benchmarks ──
echo ""
echo "[$(date +%H:%M)] DAY 3-4: Running C3,C4,C7,C8,C9,C12 on all benchmarks..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C3 C4 C7 C8 C9 C12 \
    --benchmarks math500 aime24 humaneval \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

# ── Hour ~4: C13 BTLA — AIME24 first (fast signal) ──
echo ""
echo "[$(date +%H:%M)] DAY 5: C13 BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C13 \
    --benchmarks aime24 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] DAY 5: C13 BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C13 \
    --benchmarks math500 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

# ── Hour ~5.5: C14 OURS+BTLA ──
echo ""
echo "[$(date +%H:%M)] DAY 6: C14 OURS+BTLA on AIME24..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C14 \
    --benchmarks aime24 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

echo ""
echo "[$(date +%H:%M)] DAY 6: C14 OURS+BTLA on MATH-500..."
uv run python scripts/day3_run_experiment.py \
    --model "$MODEL" \
    --conditions C14 \
    --benchmarks math500 \
    --signals-dir "$SIGNALS" \
    --tensor-parallel 1

# ── Hour ~7: Results ──
echo ""
echo "[$(date +%H:%M)] ANALYSIS..."
uv run python scripts/analyze_results.py

echo ""
echo "=============================================="
echo "  EXPERIMENT COMPLETE: $(date)"
echo "=============================================="
echo ""
echo "  GO/NO-GO #2: Check C14 vs C13 on AIME24"
cat "$CONDITIONS/C13/aime24/summary.json" 2>/dev/null
echo ""
cat "$CONDITIONS/C14/aime24/summary.json" 2>/dev/null
echo ""
echo "  If C14 accuracy > C13 accuracy → ORTHOGONALITY CONFIRMED"
echo "=============================================="
