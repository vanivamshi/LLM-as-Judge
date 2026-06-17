#!/usr/bin/env python3
"""Phase 2: run prompted pairwise judges on shallow and deep domains."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.eval.runner import (
    load_deep_examples,
    load_shallow_examples,
    run_pairwise_evaluation,
    save_results,
)
from src.judges.cache import JudgeCache


def _judge_list(config: dict, include_teacher: bool, judges: list[str] | None) -> list[dict]:
    selected = []
    if include_teacher:
        selected.append(config["teacher_judge"])
    for judge in config["small_judges"]:
        selected.append(judge)
    if judges:
        selected = [j for j in selected if j["name"] in judges]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--domain", choices=["shallow", "deep", "both"], default="both")
    parser.add_argument("--judges", nargs="*", help="Subset of judge names to run")
    parser.add_argument("--include-teacher", action="store_true")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--provider-override", default=None, help="Force provider for all judges")
    parser.add_argument("--concurrency", type=int, default=None, help="Async inference concurrency")
    parser.add_argument("--no-cache", action="store_true", help="Disable judge result cache")
    parser.add_argument(
        "--with-abstention",
        action="store_true",
        help="Enable abstention routing to teacher/human on low confidence",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = config["evaluation"]["cache_dir"]
    results_dir = ensure_dir(config["evaluation"]["results_dir"])
    max_samples = args.max_samples or config["evaluation"].get("max_samples")
    temperature = config["evaluation"]["pairwise_temperature"]
    inference_cfg = config.get("inference", {})
    abstention_cfg = config.get("abstention", {})
    concurrency = args.concurrency or inference_cfg.get("concurrency", 8)
    cache = JudgeCache(
        cache_dir,
        enabled=not args.no_cache and inference_cfg.get("cache_enabled", True),
    )

    judge_cfgs = _judge_list(config, args.include_teacher, args.judges)
    if args.provider_override:
        for cfg in judge_cfgs:
            cfg["provider"] = args.provider_override

    with_abstention = args.with_abstention or abstention_cfg.get("enabled", False)
    teacher_cfg = dict(config["teacher_judge"]) if with_abstention else None

    all_results = {"phase": 2, "domains": {}}

    if args.domain in {"shallow", "both"}:
        shallow_examples = load_shallow_examples(cache_dir=cache_dir)
        shallow_results = {}
        for judge_cfg in judge_cfgs:
            result = run_pairwise_evaluation(
                judge_cfg,
                shallow_examples,
                temperature=temperature,
                position_consistent=False,
                max_samples=max_samples,
                concurrency=concurrency,
                cache=cache,
                with_abstention=with_abstention,
                teacher_cfg=teacher_cfg,
                abstention_config={
                    "confidence_threshold": abstention_cfg.get("confidence_threshold", 0.6),
                    "self_consistency_samples": config["calibration"]["self_consistency_samples"],
                    "self_consistency_temperature": config["calibration"][
                        "self_consistency_temperature"
                    ],
                },
            )
            shallow_results[judge_cfg["name"]] = result["metrics"]
            save_results(
                result,
                results_dir / f"phase2_shallow_{judge_cfg['name'].replace('/', '_')}.json",
            )
        all_results["domains"]["shallow"] = shallow_results

    if args.domain in {"deep", "both"}:
        deep_examples = load_deep_examples(cache_dir=cache_dir)
        deep_results = {}
        for judge_cfg in judge_cfgs:
            result = run_pairwise_evaluation(
                judge_cfg,
                deep_examples,
                temperature=temperature,
                position_consistent=True,
                max_samples=max_samples,
                concurrency=concurrency,
                cache=cache,
                with_abstention=with_abstention,
                teacher_cfg=teacher_cfg,
                abstention_config={
                    "confidence_threshold": abstention_cfg.get("confidence_threshold", 0.6),
                    "self_consistency_samples": config["calibration"]["self_consistency_samples"],
                    "self_consistency_temperature": config["calibration"][
                        "self_consistency_temperature"
                    ],
                },
            )
            deep_results[judge_cfg["name"]] = result["metrics"]
            save_results(
                result,
                results_dir / f"phase2_deep_{judge_cfg['name'].replace('/', '_')}.json",
            )
        all_results["domains"]["deep"] = deep_results

    summary_path = results_dir / "phase2_summary.json"
    ceiling_path = results_dir / "phase1_ceiling.json"
    if ceiling_path.exists() and "shallow" in all_results["domains"]:
        with ceiling_path.open() as f:
            ceiling = json.load(f)
        for judge_name, metrics in all_results["domains"]["shallow"].items():
            metrics["vs_human_ceiling"] = {
                "human_human_agreement": ceiling["agreement_rate"],
                "judge_agreement": metrics["agreement_rate"],
                "gap": (
                    ceiling["agreement_rate"] - metrics["agreement_rate"]
                    if metrics["agreement_rate"] == metrics["agreement_rate"]
                    else None
                ),
            }

    with summary_path.open("w") as f:
        json.dump(all_results, f, indent=2)

    print(json.dumps(all_results, indent=2))
    print(f"\nSaved summary to {summary_path}")


if __name__ == "__main__":
    main()
