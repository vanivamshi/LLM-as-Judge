#!/usr/bin/env python3
"""Phase 1: compute human-human agreement ceiling on MT-Bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.data.loaders import load_mt_bench_human
from src.eval.metrics import human_human_ceiling


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None, help="Path to phase0.yaml")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = config["evaluation"]["cache_dir"]
    results_dir = ensure_dir(config["evaluation"]["results_dir"])

    ratings = load_mt_bench_human(cache_dir=cache_dir)
    ceiling = human_human_ceiling(ratings)
    ceiling["dataset"] = config["domains"]["shallow"]["dataset"]
    ceiling["domain"] = "shallow"
    ceiling["note"] = (
        "This is the human-human agreement ceiling. "
        "Compare small-judge metrics against these numbers in Phase 2."
    )

    output_path = Path(args.output) if args.output else results_dir / "phase1_ceiling.json"
    with output_path.open("w") as f:
        json.dump(ceiling, f, indent=2)

    print(json.dumps(ceiling, indent=2))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
