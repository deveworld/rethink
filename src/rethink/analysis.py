"""Results analysis: tables, plots, and stratified breakdowns."""

import json
from pathlib import Path

import pandas as pd

from .evaluate import normalize_answer


# Rough token-cost multipliers relative to C0 baseline (1 forward pass).
COST_MULTIPLIERS: dict[str, float] = {
    "C0": 1.0,
    "C1a": 1.1,
    "C1b": 1.1,
    "C2": 1.1,
    "C3": 1.1,
    "C4": 1.2,
    "C4a": 1.2,
    "C4b": 1.2,
    "C5a": 1.3,
    "C5b": 1.3,
    "C6": 1.1,
    "C7": 1.2,
    "C7-extract": 1.1,       # short pass-2 (~190 tokens avg)
    "C7-scaffold": 1.2,      # medium pass-2 (~271 tokens avg)
    "C7-scaffold-long": 1.2,  # long pass-2 (~283 tokens avg)
    "C8": 1.1,
    "C9": 2.0,
    "C10": 2.2,
    "C11": 1.2,
    "C12": 1.2,
    "C13": 20.0,
    "C14": 21.0,
    "C15": 1.3,
    "C16": 1.5,
}


# ---------------------------------------------------------------------------
# 1. Load all results
# ---------------------------------------------------------------------------

def load_all_results(results_dir: Path) -> pd.DataFrame:
    """Load all summary.json files from results/conditions/*/*/summary.json.

    Returns a DataFrame with columns:
        condition, benchmark, accuracy, baseline_accuracy, gain,
        repair, damage, net, ratio
    """
    results_dir = Path(results_dir)
    records: list[dict] = []

    if not results_dir.exists():
        return _empty_results_df()

    for summary_path in sorted(results_dir.glob("*/*/summary.json")):
        try:
            with open(summary_path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        records.append({
            "condition": data.get("condition", ""),
            "benchmark": data.get("benchmark", ""),
            "accuracy": data.get("accuracy", 0.0),
            "baseline_accuracy": data.get("baseline_accuracy", 0.0),
            "gain": data.get("gain", 0.0),
            "repair": data.get("repair", 0),
            "damage": data.get("damage", 0),
            "net": data.get("net", 0),
            "ratio": data.get("ratio", 0.0),
        })

    if not records:
        return _empty_results_df()

    return pd.DataFrame(records)


def _empty_results_df() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "condition", "benchmark", "accuracy", "baseline_accuracy",
        "gain", "repair", "damage", "net", "ratio",
    ])


# ---------------------------------------------------------------------------
# 2. LaTeX results table
# ---------------------------------------------------------------------------

def make_results_table(df: pd.DataFrame) -> str:
    r"""Generate a LaTeX-formatted results table.

    Rows = conditions, Columns = benchmarks.
    Cells show accuracy (gain), e.g. ``72.4 (+1.2)``.
    """
    if df.empty:
        return "% No results data available.\n"

    benchmarks = sorted(df["benchmark"].unique())
    conditions = sorted(df["condition"].unique())

    col_spec = "l" + "c" * len(benchmarks)
    header_row = " & ".join(["Condition"] + [_bench_label(b) for b in benchmarks])

    lines: list[str] = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Accuracy and gain (pp) across conditions and benchmarks.}",
        r"\label{tab:results}",
        rf"\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        header_row + r" \\",
        r"\midrule",
    ]

    for cond in conditions:
        cells = [cond]
        for bench in benchmarks:
            row = df[(df["condition"] == cond) & (df["benchmark"] == bench)]
            if row.empty:
                cells.append("---")
            else:
                acc = row.iloc[0]["accuracy"]
                gain = row.iloc[0]["gain"]
                sign = "+" if gain >= 0 else ""
                cells.append(f"{acc:.1f} ({sign}{gain:.1f})")
        lines.append(" & ".join(cells) + r" \\")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    return "\n".join(lines)


def _bench_label(name: str) -> str:
    labels = {
        "math500": "MATH-500",
        "humaneval": "HumanEval",
        "aime24": "AIME 2024",
        "gpqa_diamond": "GPQA-D",
    }
    return labels.get(name, name)


# ---------------------------------------------------------------------------
# 3. Cost-accuracy frontier
# ---------------------------------------------------------------------------

def make_cost_frontier(df: pd.DataFrame) -> str:
    """Generate data for a cost-accuracy frontier plot.

    Returns a text table with columns: condition, cost_multiplier,
    and one accuracy column per benchmark.
    """
    if df.empty:
        return "% No results data available for cost frontier.\n"

    benchmarks = sorted(df["benchmark"].unique())
    conditions = sorted(df["condition"].unique())

    header = f"{'Condition':<10} {'Cost':>6}" + "".join(
        f"  {_bench_label(b):>12}" for b in benchmarks
    )
    sep = "-" * len(header)

    rows: list[str] = [header, sep]
    for cond in conditions:
        cost = COST_MULTIPLIERS.get(cond, 1.0)
        parts = [f"{cond:<10} {cost:>5.1f}x"]
        for bench in benchmarks:
            row = df[(df["condition"] == cond) & (df["benchmark"] == bench)]
            if row.empty:
                parts.append(f"  {'---':>12}")
            else:
                acc = row.iloc[0]["accuracy"]
                parts.append(f"  {acc:>11.1f}%")
        rows.append("".join(parts))

    return "\n".join(rows)


# ---------------------------------------------------------------------------
# 4. Difficulty stratification (MATH-500)
# ---------------------------------------------------------------------------

def difficulty_stratification(
    traces_dir: Path | str,
    conditions_dir: Path | str,
    benchmark: str = "math500",
) -> pd.DataFrame:
    """Group MATH-500 results by difficulty level and show per-level accuracy.

    This directly addresses the Step Entropy AIME24 regression criticism by
    showing whether gains are uniform or concentrated on easy problems.

    Parameters
    ----------
    traces_dir : Path
        Directory containing C0 baseline trace JSON files
        (e.g. ``results/traces/math500/``).
    conditions_dir : Path
        Directory containing condition results
        (e.g. ``results/conditions/``).
    benchmark : str
        Benchmark name (default ``math500``).
    """
    traces_dir = Path(traces_dir)
    conditions_dir = Path(conditions_dir)

    # Load baseline traces to get difficulty levels and gold answers
    bench_traces = traces_dir / benchmark
    if not bench_traces.exists():
        return pd.DataFrame(columns=["level", "condition", "accuracy", "n"])

    id_to_level: dict[str, str] = {}
    id_to_gold: dict[str, str] = {}
    id_to_baseline_correct: dict[str, bool] = {}

    for tf in sorted(bench_traces.glob("*.json")):
        try:
            with open(tf) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue
        qid = data.get("id", tf.stem)
        level = data.get("level", "unknown")
        gold = data.get("gold", "")
        answer = data.get("answer", "")
        id_to_level[qid] = level
        id_to_gold[qid] = gold
        id_to_baseline_correct[qid] = (
            normalize_answer(answer) == normalize_answer(gold) if gold else False
        )

    if not id_to_level:
        return pd.DataFrame(columns=["level", "condition", "accuracy", "n"])

    # Add baseline condition
    records: list[dict] = []
    levels = sorted(set(id_to_level.values()))

    for level in levels:
        ids_at_level = [qid for qid, lv in id_to_level.items() if lv == level]
        n = len(ids_at_level)
        if n == 0:
            continue
        correct = sum(1 for qid in ids_at_level if id_to_baseline_correct.get(qid, False))
        records.append({
            "level": level,
            "condition": "C0",
            "accuracy": correct / n * 100,
            "n": n,
        })

    # Load each condition's per-problem results
    if conditions_dir.exists():
        for cond_dir in sorted(conditions_dir.iterdir()):
            if not cond_dir.is_dir():
                continue
            cond_name = cond_dir.name
            bench_dir = cond_dir / benchmark
            if not bench_dir.exists():
                continue

            id_to_cond_correct: dict[str, bool] = {}
            for rf in sorted(bench_dir.glob("*.json")):
                if rf.name == "summary.json":
                    continue
                try:
                    with open(rf) as f:
                        rdata = json.load(f)
                except (json.JSONDecodeError, OSError):
                    continue
                qid = rdata.get("id", rf.stem)
                gold = rdata.get("gold", id_to_gold.get(qid, ""))
                denoised = rdata.get("denoised_answer", "")
                if gold:
                    id_to_cond_correct[qid] = (
                        normalize_answer(denoised) == normalize_answer(gold)
                    )

            for level in levels:
                ids_at_level = [
                    qid for qid, lv in id_to_level.items()
                    if lv == level and qid in id_to_cond_correct
                ]
                n = len(ids_at_level)
                if n == 0:
                    continue
                correct = sum(1 for qid in ids_at_level if id_to_cond_correct.get(qid, False))
                records.append({
                    "level": level,
                    "condition": cond_name,
                    "accuracy": correct / n * 100,
                    "n": n,
                })

    if not records:
        return pd.DataFrame(columns=["level", "condition", "accuracy", "n"])

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 5. Repair / damage decomposition table
# ---------------------------------------------------------------------------

def repair_damage_table(df: pd.DataFrame) -> str:
    """Format repair/damage decomposition as a readable table.

    Columns: Condition | Benchmark | Repair | Damage | Net | Ratio
    """
    if df.empty:
        return "No repair/damage data available."

    header = (
        f"{'Condition':<10} {'Benchmark':<12} "
        f"{'Repair':>7} {'Damage':>7} {'Net':>5} {'Ratio':>6}"
    )
    sep = "-" * len(header)
    lines = [header, sep]

    for _, row in df.sort_values(["condition", "benchmark"]).iterrows():
        lines.append(
            f"{row['condition']:<10} {row['benchmark']:<12} "
            f"{int(row['repair']):>7} {int(row['damage']):>7} "
            f"{int(row['net']):>5} {row['ratio']:>6.2f}"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 6. Answer-inclusive error rate
# ---------------------------------------------------------------------------

def answer_inclusive_rate(traces_dir: Path | str, benchmark: str) -> float:
    """Estimate the answer-inclusive error rate for C0.

    Among C0 wrong answers, what fraction contains the gold answer
    somewhere in the thinking trace?  A high rate suggests the model
    *knew* the answer but was led astray by noisy reasoning.

    Returns the rate as a float in [0, 1], or 0.0 if no data.
    """
    traces_dir = Path(traces_dir)
    bench_dir = traces_dir / benchmark

    if not bench_dir.exists():
        return 0.0

    wrong_count = 0
    inclusive_count = 0

    for tf in sorted(bench_dir.glob("*.json")):
        try:
            with open(tf) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        gold = data.get("gold", "")
        answer = data.get("answer", "")
        trace = data.get("trace", "")

        if not gold:
            continue

        # Check if baseline answer is wrong
        if normalize_answer(answer) == normalize_answer(gold):
            continue  # correct — skip

        wrong_count += 1

        # Check if gold appears anywhere in the trace (try both normalized
        # and raw forms to avoid false negatives from normalisation stripping).
        trace_lower = trace.lower()
        gold_norm = normalize_answer(gold)
        gold_raw_lower = gold.strip().lower()
        if (gold_norm and gold_norm in trace_lower) or (
            gold_raw_lower and gold_raw_lower in trace_lower
        ):
            inclusive_count += 1

    if wrong_count == 0:
        return 0.0

    return inclusive_count / wrong_count
