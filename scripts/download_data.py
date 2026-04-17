#!/usr/bin/env python3
"""Download all benchmark datasets and cache them as local JSON files.

Usage:
    uv run python scripts/download_data.py [--data-dir data/]

This uses the loaders in ``rethink.data`` (which pull from HuggingFace)
and writes one JSON file per benchmark into the target directory.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rethink.data import BENCHMARKS


def main():
    parser = argparse.ArgumentParser(description="Download and cache benchmark datasets")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "data",
        help="Directory to save cached JSON files (default: data/)",
    )
    args = parser.parse_args()

    args.data_dir.mkdir(parents=True, exist_ok=True)

    # Use a non-existent directory as data_dir so loaders skip the local
    # cache and always fetch from HuggingFace.
    no_cache_dir = Path("/tmp/_rethink_no_cache_sentinel")

    for name, loader in BENCHMARKS.items():
        out_path = args.data_dir / f"{name}.json"
        print(f"Downloading {name}...")
        try:
            data = loader(data_dir=no_cache_dir)
            with open(out_path, "w") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            print(f"  Saved {len(data)} items to {out_path}")
        except Exception as exc:
            print(f"  ERROR downloading {name}: {exc}", file=sys.stderr)

    print("\nDone.")


if __name__ == "__main__":
    main()
