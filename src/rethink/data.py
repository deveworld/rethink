"""Benchmark data loading: MATH-500, HumanEval, AIME24, GPQA Diamond.

Loaders check for a local JSON cache in *data_dir* (default ``data/``
relative to the repo root) before hitting HuggingFace.  Run
``scripts/download_data.py`` to populate the cache.
"""

import json
import logging
from pathlib import Path

from datasets import load_dataset

logger = logging.getLogger(__name__)

# Default cache directory: <repo_root>/data/
_DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data"


def _load_local_cache(name: str, data_dir: Path | None) -> list[dict] | None:
    """Return cached data from ``<data_dir>/<name>.json`` if it exists."""
    base = data_dir if data_dir is not None else _DEFAULT_DATA_DIR
    cache_path = base / f"{name}.json"
    if cache_path.exists():
        logger.info("Loading %s from local cache: %s", name, cache_path)
        try:
            with open(cache_path) as f:
                return json.load(f)
        except json.JSONDecodeError:
            logger.warning("Corrupted JSON cache at %s, ignoring", cache_path)
            return None
    return None


def load_math500(data_dir: Path | None = None) -> list[dict]:
    cached = _load_local_cache("math500", data_dir)
    if cached is not None:
        return cached

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [
        {
            "id": f"math500_{i}",
            "prompt": row["problem"],
            "gold": row["answer"],
            "level": row.get("level", ""),
            "subject": row.get("subject", ""),
        }
        for i, row in enumerate(ds)
    ]


def load_humaneval(data_dir: Path | None = None) -> list[dict]:
    cached = _load_local_cache("humaneval", data_dir)
    if cached is not None:
        return cached

    ds = load_dataset("openai/openai_humaneval", split="test")
    return [
        {
            "id": row["task_id"].replace("/", "_"),
            "prompt": _format_humaneval_prompt(row),
            "gold": row["canonical_solution"],
            "entry_point": row["entry_point"],
            "test": row["test"],
        }
        for row in ds
    ]


def load_aime24(data_dir: Path | None = None) -> list[dict]:
    cached = _load_local_cache("aime24", data_dir)
    if cached is not None:
        return cached

    ds = load_dataset("Maxwell-Jia/AIME_2024", split="train")
    return [
        {
            "id": f"aime24_{i}",
            "prompt": row["Problem"],
            "gold": str(row["Answer"]),
        }
        for i, row in enumerate(ds)
    ]


def load_gpqa_diamond(data_dir: Path | None = None) -> list[dict]:
    cached = _load_local_cache("gpqa_diamond", data_dir)
    if cached is not None:
        return cached

    # Idavidrein/gpqa is a gated dataset requiring authentication.
    # Try loading with trust_remote_code; if that fails, try the
    # ungated mirror.  If nothing works, raise a clear error.
    sources = [
        {"path": "Idavidrein/gpqa", "name": "gpqa_diamond", "kwargs": {"trust_remote_code": True}},
        {"path": "lmms-lab/gpqa", "name": "gpqa_diamond", "kwargs": {}},
    ]
    ds = None
    for src in sources:
        try:
            ds = load_dataset(src["path"], src["name"], split="train", **src["kwargs"])
            logger.info("Loaded GPQA Diamond from %s", src["path"])
            break
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load GPQA from %s: %s", src["path"], exc)

    if ds is None:
        raise RuntimeError(
            "Failed to load GPQA Diamond. The primary source (Idavidrein/gpqa) "
            "is a gated dataset — you must accept the licence and run "
            "`huggingface-cli login` first, or provide a HF_TOKEN environment "
            "variable.  See https://huggingface.co/datasets/Idavidrein/gpqa"
        )

    return [
        {
            "id": f"gpqa_{i}",
            "prompt": row["Question"],
            "gold": row["Correct Answer"],
            "choices": [
                row["Correct Answer"],
                row.get("Incorrect Answer 1", ""),
                row.get("Incorrect Answer 2", ""),
                row.get("Incorrect Answer 3", ""),
            ],
        }
        for i, row in enumerate(ds)
    ]


BENCHMARKS = {
    "math500": load_math500,
    "humaneval": load_humaneval,
    "aime24": load_aime24,
    "gpqa_diamond": load_gpqa_diamond,
}


def load_benchmark(name: str, data_dir: Path | None = None) -> list[dict]:
    if name not in BENCHMARKS:
        raise ValueError(f"Unknown benchmark: {name}. Available: {list(BENCHMARKS)}")
    return BENCHMARKS[name](data_dir)


def _format_humaneval_prompt(row: dict) -> str:
    return (
        f"Complete the following Python function.\n\n"
        f"{row['prompt']}"
    )
