#!/usr/bin/env python3
"""Phase 5: calibration via self-consistency on a sample of examples."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tqdm import tqdm

from src.calibration.confidence import evaluate_calibration, self_consistency_confidence
from src.config import ensure_dir, load_config
from src.eval.runner import load_deep_examples, load_shallow_examples, save_results
from src.judges.pairwise import make_pairwise_judge
from src.judges.cache import JudgeCache


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--domain", choices=["shallow", "deep"], default="deep")
    parser.add_argument("--judge", required=True)
    parser.add_argument("--max-samples", type=int, default=50)
    args = parser.parse_args()

    config = load_config(args.config)
    cache_dir = config["evaluation"]["cache_dir"]
    results_dir = ensure_dir(config["evaluation"]["results_dir"])
    cal_cfg = config["calibration"]

    judge_cfg = None
    for candidate in config["small_judges"] + [config["teacher_judge"]]:
        if candidate["name"] == args.judge:
            judge_cfg = dict(candidate)
            break
    if judge_cfg is None:
        raise SystemExit(f"Judge not found: {args.judge}")

    examples = (
        load_shallow_examples(cache_dir=cache_dir)
        if args.domain == "shallow"
        else load_deep_examples(cache_dir=cache_dir)
    )
    examples = examples[: args.max_samples]

    client_cache = JudgeCache(cache_dir, enabled=True)
    judge = make_pairwise_judge(judge_cfg, temperature=0.0, cache=client_cache, async_client=True)

    async def _run() -> list[dict]:
        records = []
        for ex in tqdm(examples, desc="Calibration"):
            sc = await self_consistency_confidence(
                judge,
                ex.question,
                ex.response_a,
                ex.response_b,
                n_samples=cal_cfg["self_consistency_samples"],
                temperature=cal_cfg["self_consistency_temperature"],
            )
            records.append(
                {
                    "example_id": ex.example_id,
                    "label": ex.label,
                    "top_decision": sc["top_decision"],
                    "confidence": sc["confidence"],
                    "decisions": sc["decisions"],
                }
            )
        return records

    records = asyncio.run(_run())

    metrics = evaluate_calibration(records)
    payload = {"judge": judge_cfg, "domain": args.domain, "metrics": metrics, "records": records}
    output_path = results_dir / f"phase5_{args.domain}_{args.judge.replace('/', '_')}.json"
    save_results(payload, output_path)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved to {output_path}")


if __name__ == "__main__":
    main()
