"""Prompt formatting for DeepSeek-R1-Distill models."""

from typing import TypeAlias

MATH_SYSTEM = (
    "Please reason step by step, and put your final answer within \\boxed{}."
)

CODE_SYSTEM = (
    "Please reason step by step, then provide the complete Python function implementation."
)

AIME_SYSTEM = (
    "Please reason step by step, and put your final answer as a single integer within \\boxed{}."
)

GPQA_SYSTEM = (
    "Please reason step by step about this science question, then provide your final answer."
)

ChatMessage: TypeAlias = dict[str, str]


def format_prompt(question: str, benchmark: str) -> list[ChatMessage]:
    """Format a question as chat messages for DeepSeek-R1-Distill models.

    DeepSeek-R1 uses chat format: the model automatically enters <think> mode
    when it receives a user message.  Returns a list of message dicts suitable
    for ``LLM.chat()``.
    """
    system = _SYSTEM_PROMPTS.get(benchmark, MATH_SYSTEM)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]


def format_reanswer_messages(
    question: str, compressed_trace: str, benchmark: str = "math500",
) -> list[ChatMessage]:
    """Format pass-2 re-answer messages.

    Returns chat messages where the assistant has already produced the
    compressed reasoning trace inside ``<think>…</think>`` tags.
    Used with ``LLM.chat(continue_final_message=True)`` so the model
    continues generating from the end of the assistant turn (i.e. it
    produces the final answer after the closing ``</think>``).

    *benchmark* selects the system prompt so the model knows the expected
    answer format (e.g. ``\\boxed{}``).
    """
    system = _SYSTEM_PROMPTS.get(benchmark, MATH_SYSTEM)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
        {
            "role": "assistant",
            "content": f"<think>\n{compressed_trace}\n</think>\n\n",
        },
    ]


_SYSTEM_PROMPTS = {
    "math500": MATH_SYSTEM,
    "humaneval": CODE_SYSTEM,
    "aime24": AIME_SYSTEM,
    "gpqa_diamond": GPQA_SYSTEM,
}


def render_reanswer_prompt(
    llm,
    question: str,
    compressed_trace: str,
    benchmark: str = "math500",
) -> str:
    """Render the pass-2 re-answer prompt as a raw string for llm.generate().

    Uses the tokenizer's chat template to render up to the user turn,
    then manually appends the assistant turn with the compressed trace
    and </think> closing. The model generates the answer after </think>.
    """
    system = _SYSTEM_PROMPTS.get(benchmark, MATH_SYSTEM)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    tokenizer = llm.get_tokenizer()

    # Render WITH generation prompt to get the correct special tokens
    # (DeepSeek-R1 uses full-width <｜Assistant｜><think>\n)
    base = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    # base ends with "<｜Assistant｜><think>\n"
    # Append our compressed trace + close thinking + answer continuation
    return base + compressed_trace + "\n</think>\n\n"


def render_continuation_prompt(
    llm,
    question: str,
    partial_trace: str,
    benchmark: str = "math500",
) -> str:
    """Render a prompt for continuing from a partial assistant trace.

    Used by ACR probes and BTLA-style completions. The model continues
    generating from the end of the partial trace (still inside <think>).
    Includes system prompt for consistency with other prompt builders.
    """
    system = _SYSTEM_PROMPTS.get(benchmark, MATH_SYSTEM)
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    tokenizer = llm.get_tokenizer()
    # add_generation_prompt=True gives us the correct special tokens
    # including <|Assistant|><think>\n
    base = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    return base + partial_trace
