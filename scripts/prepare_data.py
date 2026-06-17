#!/usr/bin/env python3
"""Download local data files required by the pipeline."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config
from src.data.categories import download_mt_bench_categories


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--categories-only",
        action="store_true",
        help="Only fetch MT-Bench category mapping (skips HuggingFace datasets)",
    )
    args = parser.parse_args()

    config = load_config()
    cache_dir = Path(config["evaluation"]["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)

    categories_path = download_mt_bench_categories()
    print(f"Saved MT-Bench categories to {categories_path}")

    if args.categories_only:
        return

    print("Downloading HuggingFace datasets (cached under data/cache/)...")
    from src.data.loaders import load_judgebench, load_mt_bench_human

    ratings = load_mt_bench_human(cache_dir=str(cache_dir))
    print(f"  MT-Bench human ratings: {len(ratings)} rows")

    judgebench = load_judgebench(cache_dir=str(cache_dir))
    print(f"  JudgeBench pairs: {len(judgebench)} rows")

    print("Data preparation complete.")


if __name__ == "__main__":
    main()
