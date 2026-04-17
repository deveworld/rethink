"""Pass 2: re-answer from compressed trace."""

from vllm import SamplingParams

from .generate import extract_python_code


def reanswer(
    llm,
    question: str,
    compressed_trace: str,
    temperature: float = 0.0,
    max_tokens: int = 2048,
    benchmark: str = "math500",
) -> str:
    """Re-prompt the model with the denoised trace for answer-only generation.

    Renders the prompt manually via the tokenizer's chat template and uses
    ``llm.generate()`` instead of ``llm.chat(continue_final_message=True)``,
    which is incompatible with some model templates (e.g. DeepSeek-R1).

    No extraction phrase — BAEE shows >20pp degradation from forcing suffixes.
    The caller should pass the appropriate max_tokens via
    ``ConditionConfig.reanswer_max_tokens``.
    """
    from .prompts import render_reanswer_prompt
    prompt = render_reanswer_prompt(llm, question, compressed_trace, benchmark=benchmark)

    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    outputs = llm.generate([prompt], params)
    return outputs[0].outputs[0].text.strip()


def reanswer_batch(
    llm,
    questions: list[str],
    compressed_traces: list[str],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    benchmark: str = "math500",
) -> list[str]:
    """Batch re-answer: all prompts in a single llm.generate() call.

    Much faster than calling reanswer() in a loop — vLLM processes all
    prompts concurrently using available KV cache slots.
    Prompts exceeding max context are skipped (return empty string).
    The caller should pass the appropriate max_tokens via
    ``ConditionConfig.reanswer_max_tokens``.
    """
    from .prompts import render_reanswer_prompt
    tokenizer = llm.get_tokenizer()
    max_len = getattr(llm.llm_engine.model_config, 'max_model_len', 32768) if hasattr(llm, 'llm_engine') else 32768

    all_prompts = []
    valid_indices = []
    for i, (q, t) in enumerate(zip(questions, compressed_traces)):
        prompt = render_reanswer_prompt(llm, q, t, benchmark=benchmark)
        tok_len = len(tokenizer.encode(prompt))
        if tok_len + max_tokens <= max_len:
            all_prompts.append(prompt)
            valid_indices.append(i)

    params = SamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
    )

    if all_prompts:
        outputs = llm.generate(all_prompts, params)
    else:
        outputs = []

    results = [""] * len(questions)
    for out, idx in zip(outputs, valid_indices):
        results[idx] = out.outputs[0].text.strip()

    skipped = len(questions) - len(valid_indices)
    if skipped:
        print(f"  ({skipped} prompts skipped — exceeded max context)")

    return results


def reanswer_with_code(
    llm,
    question: str,
    compressed_trace: str,
    temperature: float = 0.0,
    max_tokens: int = 256,
    benchmark: str = "math500",
) -> dict:
    """Like :func:`reanswer` but returns both raw answer and extracted code."""
    raw = reanswer(llm, question, compressed_trace, temperature, max_tokens, benchmark=benchmark)
    return {
        "answer": raw,
        "code": extract_python_code(raw),
    }
