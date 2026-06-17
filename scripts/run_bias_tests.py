#!/usr/bin/env python3
"""Phase 3: run bias tests on shallow and deep domains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bias.tests import run_bias_suite
from src.config import ensure_dir, load_config
from src.eval.runner import load_deep_examples, load_shallow_examples, save_results
from src.judges.cache import JudgeCache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--domain", choices=["shallow", "deep"], required=True)
    parser.add_argument("--judge", required=True, help="Judge name from config")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--concurrency", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = config["evaluation"]["cache_dir"]
    results_dir = ensure_dir(config["evaluation"]["results_dir"])
    max_samples = args.max_samples or config["evaluation"].get("max_samples")
    inference_cfg = config.get("inference", {})
    cache = JudgeCache(
        cache_dir,
        enabled=not args.no_cache and inference_cfg.get("cache_enabled", True),
    )
    concurrency = args.concurrency or inference_cfg.get("concurrency", 8)

    judge_cfg = None
    for candidate in config["small_judges"] + [config["teacher_judge"]]:
        if candidate["name"] == args.judge:
            judge_cfg = dict(candidate)
            break
    if judge_cfg is None:
        raise SystemExit(f"Judge not found in config: {args.judge}")

    if args.domain == "shallow":
        examples = load_shallow_examples(cache_dir=cache_dir)
    else:
        examples = load_deep_examples(cache_dir=cache_dir)

    result = run_bias_suite(
        judge_cfg,
        examples,
        task_model_family=config["task_model"]["family"],
        max_samples=max_samples,
        concurrency=concurrency,
        cache=cache,
    )

    output_path = results_dir / f"phase3_{args.domain}_{args.judge.replace('/', '_')}.json"
    save_results(result, output_path)
    print(json.dumps(result["tests"], indent=2))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
