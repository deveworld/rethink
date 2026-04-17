#!/usr/bin/env python3
"""Analyze C7 vs C4 and C14 vs C13 to understand pivot direction."""
import json, glob, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.evaluate import normalize_answer
from rethink.segment import segment_trace

def load_results(condition, benchmark):
    files = sorted(glob.glob(f"results/conditions/{condition}/{benchmark}/*.json"))
    out = {}
    for f in files:
        d = json.load(open(f))
        if "id" in d:
            out[d["id"]] = d
    return out

def load_traces(benchmark):
    files = sorted(glob.glob(f"results/traces/{benchmark}/*.json"))
    return {json.load(open(f))["id"]: json.load(open(f)) for f in files}

def load_signals(benchmark):
    files = sorted(glob.glob(f"results/signals/{benchmark}/*.json"))
    return {json.load(open(f))["id"]: json.load(open(f)) for f in files}

for bench in ["aime24", "math500"]:
    traces = load_traces(bench)
    signals = load_signals(bench)

    c4 = load_results("C4", bench)
    c7 = load_results("C7", bench)

    if not c7:
        continue

    print(f"\n{'='*60}")
    print(f"  {bench.upper()}: C7 vs C4 Analysis")
    print(f"{'='*60}")

    # C7 repairs
    c7_repairs = []
    for qid in sorted(c7.keys()):
        r = c7[qid]
        gold = normalize_answer(r.get("gold", ""))
        orig = normalize_answer(r.get("original_answer", ""))
        deno = normalize_answer(r.get("denoised_answer", ""))
        if orig != gold and deno == gold:
            sig = signals.get(qid, {})
            t = traces.get(qid, {})
            c7_repairs.append({
                "id": qid,
                "gold": r.get("gold", ""),
                "n_steps": sig.get("n_steps", 0),
                "t_rec": sig.get("t_rec"),
                "tokens": t.get("total_tokens", 0),
            })

    print(f"\nC7 repairs: {len(c7_repairs)}")
    for rep in c7_repairs[:5]:
        print(f"  {rep['id']}: steps={rep['n_steps']}, t_rec={rep['t_rec']}, tokens={rep['tokens']}")

    # C4 on same questions
    print(f"\nC4 on C7-repaired questions:")
    for rep in c7_repairs[:5]:
        qid = rep["id"]
        if qid in c4:
            r4 = c4[qid]
            gold = normalize_answer(r4.get("gold", ""))
            deno4 = normalize_answer(r4.get("denoised_answer", ""))
            match = "RIGHT" if deno4 == gold else "WRONG"
            print(f"  {qid}: C4={match}")

    # C7 damages
    c7_damages = []
    for qid in sorted(c7.keys()):
        r = c7[qid]
        gold = normalize_answer(r.get("gold", ""))
        orig = normalize_answer(r.get("original_answer", ""))
        deno = normalize_answer(r.get("denoised_answer", ""))
        if orig == gold and deno != gold:
            c7_damages.append(qid)
    print(f"\nC7 damages: {len(c7_damages)}")

    # Signal distribution for repairs vs all
    repair_eats = []
    all_eats = []
    for qid, sig in signals.items():
        eat_vals = [e for e in sig.get("eat", []) if e != 0.0]
        if eat_vals:
            avg_eat = sum(eat_vals) / len(eat_vals)
            all_eats.append(avg_eat)
            if qid in [r["id"] for r in c7_repairs]:
                repair_eats.append(avg_eat)

    if all_eats:
        print(f"\nAvg EAT (all): {sum(all_eats)/len(all_eats):.3f}")
    if repair_eats:
        print(f"Avg EAT (C7 repairs): {sum(repair_eats)/len(repair_eats):.3f}")

# C14 vs C13 analysis
c13 = load_results("C13", "aime24")
c14 = load_results("C14", "aime24")

if c13 and c14:
    print(f"\n{'='*60}")
    print(f"  C14 vs C13 Damage Analysis (AIME24)")
    print(f"{'='*60}")

    c13_right_c14_wrong = []
    for qid in sorted(c14.keys()):
        r14 = c14[qid]
        r13 = c13.get(qid, {})
        gold = normalize_answer(r14.get("gold", ""))
        c13_ans = normalize_answer(r13.get("denoised_answer", ""))
        c14_ans = normalize_answer(r14.get("denoised_answer", ""))
        if c13_ans == gold and c14_ans != gold:
            c13_right_c14_wrong.append(qid)
            print(f"  {qid}: C13 correct, C14 wrong")
            print(f"    C14 answer: {r14.get('denoised_answer', '')[:100]}")

    print(f"\nC13 right -> C14 wrong: {len(c13_right_c14_wrong)}/{len(c14)}")

print("\nDONE")
