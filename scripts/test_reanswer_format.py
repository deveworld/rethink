#!/usr/bin/env python3
"""Quick test: which reanswer prompt format actually works with DeepSeek-R1?

Tests 3 approaches on 5 MATH-500 traces:
  A) Current: <think>trace</think>\n\n  (model should answer after </think>)
  B) No close: <think>trace  (model continues thinking, eventually answers)
  C) Chat: put trace in user message, ask for answer directly
"""
import json, sys, glob
from pathlib import Path
from vllm import LLM, SamplingParams

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rethink.segment import segment_trace
from rethink.compress import SKIP_TOKEN

MODEL = sys.argv[1] if len(sys.argv) > 1 else "/workspace/models/DeepSeek-R1-Distill-Qwen-32B"

# Load 5 traces
files = sorted(glob.glob("results/traces/math500/*.json"))[:5]
traces = [json.load(open(f)) for f in files]

print(f"Loading model...")
llm = LLM(model=MODEL, max_model_len=8192, gpu_memory_utilization=0.95,
          kv_cache_dtype="fp8_e5m2", trust_remote_code=True)
tokenizer = llm.get_tokenizer()

for t in traces:
    question = t["prompt"]
    trace = t["trace"]
    gold = t.get("gold", "?")

    # Simple compression: keep first 3 steps + last step
    steps = segment_trace(trace)
    if len(steps) > 5:
        compressed = "\n\n".join([steps[0], steps[1], SKIP_TOKEN, steps[-1]])
    else:
        compressed = trace

    # Build base (user message)
    msgs_base = [
        {"role": "system", "content": "Please reason step by step, and put your final answer within \\boxed{}."},
        {"role": "user", "content": question},
    ]
    base = tokenizer.apply_chat_template(msgs_base, tokenize=False, add_generation_prompt=True)

    # === Approach A: Close </think> ===
    prompt_a = base + compressed + "\n</think>\n\n"

    # === Approach B: No close (continue thinking) ===
    prompt_b = base + compressed + "\n\n"

    # === Approach C: Chat - trace as user context ===
    msgs_c = [
        {"role": "system", "content": "You already solved this problem. Based on your reasoning below, provide ONLY the final answer within \\boxed{}."},
        {"role": "user", "content": f"Problem: {question}\n\nYour reasoning:\n{compressed}\n\nFinal answer:"},
    ]
    prompt_c = tokenizer.apply_chat_template(msgs_c, tokenize=False, add_generation_prompt=True)

    prompts = [prompt_a, prompt_b, prompt_c]
    params = SamplingParams(temperature=0.0, max_tokens=512)
    outputs = llm.generate(prompts, params)

    print(f"\n{'='*60}")
    print(f"ID: {t['id']} | Gold: {gold[:50]}")
    print(f"{'='*60}")

    labels = ["A (</think>)", "B (no close)", "C (chat)"]
    for label, out in zip(labels, outputs):
        text = out.outputs[0].text.strip()
        has_boxed = "\\boxed{" in text
        preview = text[:150].replace("\n", " ")
        print(f"\n  {label}:")
        print(f"    boxed: {has_boxed}")
        print(f"    output: {preview}...")

print("\n\nDONE")
