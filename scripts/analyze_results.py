#!/usr/bin/env python3
"""Generate final results tables and visualizations.

Usage:
    uv run python scripts/analyze_results.py
    uv run python scripts/analyze_results.py --results-dir results/conditions
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rethink.analysis import (
    load_all_results,
    make_results_table,
    make_cost_frontier,
    difficulty_stratification,
    repair_damage_table,
    answer_inclusive_rate,
)


def main():
    parser = argparse.ArgumentParser(
        description="Analyze experiment results and print tables",
    )
    parser.add_argument(
        "--results-dir", type=Path, default=Path("results/conditions"),
        help="Directory containing condition results (default: results/conditions)",
    )
    parser.add_argument(
        "--traces-dir", type=Path, default=Path("results/traces"),
        help="Directory containing C0 baseline traces (default: results/traces)",
    )
    parser.add_argument(
        "--benchmarks", nargs="+", default=["math500", "humaneval", "aime24"],
        help="Benchmarks to include in analysis",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("ReThink Results Analysis")
    print("=" * 70)

    # ---------------------------------------------------------------
    # 1. Load all results
    # ---------------------------------------------------------------
    df = load_all_results(args.results_dir)
    print(f"\nLoaded {len(df)} condition-benchmark results.")

    if df.empty:
        print("\nNo results data found. Run experiments first, then re-run this script.")
        print(f"  Expected: {args.results_dir}/<condition>/<benchmark>/summary.json")
    else:
        print(f"Conditions: {sorted(df['condition'].unique())}")
        print(f"Benchmarks: {sorted(df['benchmark'].unique())}")

    # ---------------------------------------------------------------
    # 2. Results table (LaTeX)
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Table 1: Main Results (LaTeX)")
    print("=" * 70)
    print(make_results_table(df))

    # ---------------------------------------------------------------
    # 3. Cost-accuracy frontier
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Table 2: Cost-Accuracy Frontier")
    print("=" * 70)
    print(make_cost_frontier(df))

    # ---------------------------------------------------------------
    # 4. Repair / damage decomposition
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Table 3: Repair / Damage Decomposition")
    print("=" * 70)
    print(repair_damage_table(df))

    # ---------------------------------------------------------------
    # 5. Difficulty stratification (MATH-500)
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Table 4: MATH-500 Difficulty Stratification")
    print("=" * 70)
    strat_df = difficulty_stratification(
        args.traces_dir, args.results_dir, benchmark="math500",
    )
    if strat_df.empty:
        print("No MATH-500 stratification data available.")
    else:
        # Pivot: rows = levels, columns = conditions
        pivot = strat_df.pivot_table(
            index="level", columns="condition", values="accuracy", aggfunc="first",
        )
        # Also show counts
        counts = strat_df[strat_df["condition"] == strat_df["condition"].iloc[0]]
        count_map = dict(zip(counts["level"], counts["n"]))

        print(f"\n{'Level':<18} {'n':>4}", end="")
        for cond in sorted(pivot.columns):
            print(f"  {cond:>8}", end="")
        print()
        print("-" * (24 + 10 * len(pivot.columns)))

        for level in sorted(pivot.index):
            n = count_map.get(level, "?")
            print(f"{level:<18} {n:>4}", end="")
            for cond in sorted(pivot.columns):
                val = pivot.loc[level, cond]
                if pd.notna(val):
                    print(f"  {val:>7.1f}%", end="")
                else:
                    print(f"  {'---':>8}", end="")
            print()

    # ---------------------------------------------------------------
    # 6. Answer-inclusive error rate
    # ---------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Table 5: Answer-Inclusive Error Rate (C0 baseline)")
    print("=" * 70)
    for bench in args.benchmarks:
        rate = answer_inclusive_rate(args.traces_dir, bench)
        print(f"  {bench:<15} {rate*100:.1f}%")

    print("\n" + "=" * 70)
    print("Analysis complete.")
    print("=" * 70)



if __name__ == "__main__":
    main()
