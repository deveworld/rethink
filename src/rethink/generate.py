"""Pass 1: generate full reasoning traces (C0 baseline)."""

import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams


def generate_traces(
    llm: LLM,
    questions: list[dict],
    output_dir: Path,
    benchmark: str,
    temperature: float = 0.0,
    max_tokens: int = 16384,
) -> list[dict]:
    """Generate full reasoning traces for a batch of questions.

    Each question dict must have 'id' and 'prompt' keys.
    Saves results as individual JSONs and returns all results.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    from .prompts import format_prompt
    conversations = [format_prompt(q["prompt"], benchmark) for q in questions]
    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    outputs = llm.chat(conversations, params)
    results = []

    for q, out in zip(questions, outputs):
        full_text = out.outputs[0].text
        trace, answer = _split_think(full_text)

        result = {
            "id": q["id"],
            "benchmark": benchmark,
            "prompt": q["prompt"],
            "full_output": full_text,
            "trace": trace,
            "answer": answer,
            "code": extract_python_code(answer),
            "total_tokens": len(out.outputs[0].token_ids),
            "gold": q.get("gold"),
            "level": q.get("level", ""),
            "subject": q.get("subject", ""),
            "entry_point": q.get("entry_point", ""),
            "test": q.get("test", ""),
        }
        results.append(result)

        safe_id = q['id'].replace("/", "_")
        out_path = output_dir / f"{safe_id}.json"
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)

    return results


def extract_python_code(text: str) -> str:
    """Extract Python code from model output.

    Looks for ```python ... ``` (or bare ``` ... ```) fenced code blocks
    and returns the concatenated code.  Falls back to the raw *text* if
    no code block is found.
    """
    # Try ```python blocks first, then bare ``` blocks
    blocks = re.findall(r"```python\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", text, re.DOTALL)
    if blocks:
        return "\n\n".join(b.strip() for b in blocks)
    return text


def _split_think(text: str) -> tuple[str, str]:
    """Split model output into thinking trace and final answer."""
    m = re.search(r"</think>(.*)", text, re.DOTALL)
    if m:
        think_end = m.start()
        trace = text[:think_end].strip()
        if trace.startswith("<think>"):
            trace = trace[len("<think>"):].strip()
        answer = m.group(1).strip()
        return trace, answer

    return text.strip(), ""
