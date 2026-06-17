#!/usr/bin/env python3
"""Phase 4: build distillation dataset and scaffold fine-tuning."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import ensure_dir, load_config
from src.distillation.dataset import build_distillation_dataset
from src.distillation.train import DistillationTrainConfig, train_judge_distillation
from src.eval.runner import load_shallow_examples, run_pairwise_evaluation, save_results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--build-only", action="store_true", help="Only build train.jsonl")
    parser.add_argument("--train", action="store_true", help="Attempt fine-tuning scaffold")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = config["evaluation"]["cache_dir"]
    results_dir = ensure_dir(config["evaluation"]["results_dir"])
    distill_cfg = config.get("distillation", {})
    output_dir = distill_cfg.get("output_dir", "data/distillation")

    shallow_examples = load_shallow_examples(cache_dir=cache_dir)
    teacher_cfg = dict(config["teacher_judge"])

    teacher_result = run_pairwise_evaluation(
        teacher_cfg,
        shallow_examples,
        max_samples=args.max_samples,
        concurrency=config.get("inference", {}).get("concurrency", 8),
    )
    save_results(teacher_result, results_dir / "phase4_teacher_labels.json")

    dataset_info = build_distillation_dataset(
        human_examples=shallow_examples,
        teacher_records=teacher_result["records"],
        output_dir=output_dir,
        teacher_human_agreement_threshold=distill_cfg.get(
            "teacher_human_agreement_threshold", 1.0
        ),
    )
    summary = {"phase": 4, "dataset": dataset_info, "status": "dataset_ready"}
    summary_path = results_dir / "phase4_summary.json"
    with summary_path.open("w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))

    if args.train and not args.build_only:
        try:
            train_judge_distillation(
                DistillationTrainConfig(
                    base_model=config["small_judges"][0]["name"],
                    train_path=dataset_info["train_path"],
                    output_dir=str(Path(output_dir) / "checkpoints"),
                )
            )
        except NotImplementedError as exc:
            print(f"\nFine-tuning scaffold: {exc}")


if __name__ == "__main__":
    main()
