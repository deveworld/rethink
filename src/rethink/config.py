"""Experiment configuration."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExperimentConfig:
    model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B"
    tensor_parallel: int = 1
    max_model_len: int = 32768
    max_gen_tokens: int = 16384

    results_dir: Path = Path("results")
    traces_dir: Path = Path("results/traces")
    conditions_dir: Path = Path("results/conditions")

    # commitment detection
    stability_window: int = 3
    eat_noise_percentile: float = 20.0
    max_retain_ratio: float = 0.6

    # BTLA
    btla_max_completions: int = 30
    btla_max_tokens: int = 8192

    # C1a oracle
    judge_model: str = "claude-sonnet-4-6-20250514"
    judge_samples: int = 5
    judge_temperature: float = 0.3
    noise_threshold: int = 4   # out of 5
    essential_threshold: int = 3

    # benchmarks
    benchmarks: list[str] = field(default_factory=lambda: [
        "math500", "humaneval", "aime24",
    ])

    @property
    def traces_path(self) -> Path:
        return self.traces_dir

    def trace_dir(self, benchmark: str) -> Path:
        return self.traces_dir / benchmark

    def condition_dir(self, condition: str, benchmark: str) -> Path:
        return self.conditions_dir / condition / benchmark
