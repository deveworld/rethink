"""Experimental conditions C0–C16."""

from dataclasses import dataclass
from enum import Enum


class Condition(Enum):
    C0_BASELINE = "C0"
    C1A_DENOISE_ORACLE = "C1a"
    C1B_BACKTRACK_ORACLE = "C1b"
    C2_ATTENTION_TOPK = "C2"
    C3_COMMITMENT_CUT = "C3"
    C4_ANCHOR_PRESERVE = "C4"
    C4A_GREEDY = "C4a"
    C4B_NONGREEDY = "C4b"
    C5A_SUMMARY_INCLUDED = "C5a"
    C5B_SUMMARY_MASKED = "C5b"
    C6_RANDOM_PRUNE = "C6"
    C7_STEP_ENTROPY = "C7"
    C8_BAEE_EARLYEXIT = "C8"
    C9_SC2 = "C9"
    C10_SC2_OURS = "C10"
    C11_NO_PLACEHOLDER = "C11"
    C12_NO_ANCHOR = "C12"
    C13_BTLA = "C13"
    C14_OURS_BTLA = "C14"
    C15_ADAPTIVE = "C15"
    C16_LONG_COT = "C16"
    C7_EXTRACT = "C7-extract"            # 256 tok
    C7_SCAFFOLD = "C7-scaffold"          # 1024 tok
    C7_SCAFFOLD_LONG = "C7-scaffold-long"  # 2048 tok


MINIMUM_VIABLE = [
    Condition.C0_BASELINE,
    Condition.C3_COMMITMENT_CUT,
    Condition.C4_ANCHOR_PRESERVE,
    Condition.C7_STEP_ENTROPY,
    Condition.C8_BAEE_EARLYEXIT,
    Condition.C9_SC2,
    Condition.C12_NO_ANCHOR,
    Condition.C13_BTLA,
    Condition.C14_OURS_BTLA,
]

MINIMUM_VIABLE_V05 = [
    Condition.C0_BASELINE,
    Condition.C7_EXTRACT,
    Condition.C7_SCAFFOLD,
    Condition.C7_SCAFFOLD_LONG,
    Condition.C9_SC2,
    Condition.C6_RANDOM_PRUNE,
]

MINIMUM_BENCHMARKS = ["math500", "humaneval", "aime24"]


@dataclass
class ConditionConfig:
    condition: Condition
    temperature: float = 0.0
    max_retain_ratio: float = 0.6
    stability_window: int = 3
    btla_max_completions: int = 10
    random_prune_ratio: float = 0.5
    reanswer_max_tokens: int = 2048  # default for scaffold approach


def get_config(condition: Condition) -> ConditionConfig:
    defaults = ConditionConfig(condition=condition)

    overrides = {
        Condition.C4B_NONGREEDY: {"temperature": 1.0},
        Condition.C6_RANDOM_PRUNE: {"random_prune_ratio": 0.5},
        Condition.C12_NO_ANCHOR: {},
        Condition.C15_ADAPTIVE: {},
        Condition.C7_EXTRACT: {"reanswer_max_tokens": 256},
        Condition.C7_SCAFFOLD: {"reanswer_max_tokens": 1024},
        Condition.C7_SCAFFOLD_LONG: {"reanswer_max_tokens": 2048},
    }

    if condition in overrides:
        for k, v in overrides[condition].items():
            setattr(defaults, k, v)

    return defaults
