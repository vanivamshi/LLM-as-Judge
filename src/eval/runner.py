from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from pathlib import Path

from tqdm import tqdm

from src.data.categories import deep_subdomain, shallow_subdomain
from src.data.types import PairwiseExample
from src.eval.failures import classify_failure, summarize_failure_taxonomy
from src.eval.metrics import (
    agreement_rate,
    bootstrap_agreement_ci,
    cohen_kappa,
    position_consistent_accuracy,
)
from src.judges.cache import JudgeCache
from src.judges.pairwise import PairwiseJudge, make_pairwise_judge
from src.judges.prompts import pairwise_prompt_meta
from src.routing.abstention import judge_with_abstention


def _example_subdomain(example: PairwiseExample) -> str:
    if example.domain == "shallow":
        return shallow_subdomain(example.metadata.get("question_id", -1))
    return deep_subdomain(example.metadata.get("source", ""))


def _compute_breakdown(
    records: list[dict],
    examples_by_id: dict[str, PairwiseExample],
    *,
    position_consistent: bool,
) -> dict:
    grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for record in records:
        example = examples_by_id.get(record["example_id"])
        if not example:
            continue
        subdomain = _example_subdomain(example)
        pred = record.get("final_decision", record.get("decision", "A=B"))
        label = record["label"]
        if position_consistent:
            if pred not in {"A>B", "B>A"} or label not in {"A>B", "B>A"}:
                continue
        grouped[subdomain].append((pred, label))

    breakdown = {}
    for subdomain, pairs in sorted(grouped.items()):
        preds, labels = zip(*pairs)
        preds = list(preds)
        labels = list(labels)
        metric_value = (
            position_consistent_accuracy(preds, labels)
            if position_consistent
            else agreement_rate(preds, labels, exclude_ties=True)
        )
        ci = bootstrap_agreement_ci(preds, labels, exclude_ties=not position_consistent)
        breakdown[subdomain] = {
            "metric": "position_consistent_accuracy" if position_consistent else "agreement_rate",
            "value": metric_value,
            "confidence_interval_95": ci,
            "num_examples": len(pairs),
            "cohen_kappa": cohen_kappa(preds, labels) if not position_consistent else None,
        }
    return breakdown


async def _judge_one(
    judge: PairwiseJudge,
    example: PairwiseExample,
    position_consistent: bool,
) -> dict:
    if position_consistent:
        first, second, aggregate = await judge.judge_position_consistent_async(
            example.question, example.response_a, example.response_b
        )
        return {
            "example_id": example.example_id,
            "domain": example.domain,
            "label": example.label,
            "decision": aggregate,
            "final_decision": aggregate,
            "trial_a": first.decision,
            "trial_b": second.decision,
            "metadata": example.metadata,
            "prompt_version": first.prompt_version,
            "prompt_hash": first.prompt_hash,
            "cache_hits": int(first.cached) + int(second.cached),
        }

    result = await judge.judge_async(example.question, example.response_a, example.response_b)
    return {
        "example_id": example.example_id,
        "domain": example.domain,
        "label": example.label,
        "decision": result.decision,
        "final_decision": result.decision,
        "metadata": example.metadata,
        "prompt_version": result.prompt_version,
        "prompt_hash": result.prompt_hash,
        "cached": result.cached,
    }


async def run_pairwise_evaluation_async(
    judge_cfg: dict,
    examples: list[PairwiseExample],
    *,
    temperature: float = 0.0,
    position_consistent: bool = False,
    max_samples: int | None = None,
    concurrency: int = 8,
    cache: JudgeCache | None = None,
    with_abstention: bool = False,
    teacher_cfg: dict | None = None,
    abstention_config: dict | None = None,
) -> dict:
    if max_samples is not None:
        examples = examples[:max_samples]

    judge = make_pairwise_judge(judge_cfg, temperature, cache, async_client=True)
    teacher = (
        make_pairwise_judge(teacher_cfg, temperature, cache, async_client=True)
        if with_abstention and teacher_cfg
        else None
    )
    abstention_config = abstention_config or {}

    semaphore = asyncio.Semaphore(max(1, concurrency))
    records: list[dict] = []

    async def _run(example: PairwiseExample) -> dict:
        async with semaphore:
            if with_abstention:
                return await judge_with_abstention(
                    small_judge=judge,
                    teacher_judge=teacher,
                    question=example.question,
                    response_a=example.response_a,
                    response_b=example.response_b,
                    confidence_threshold=abstention_config.get("confidence_threshold", 0.6),
                    self_consistency_samples=abstention_config.get("self_consistency_samples", 5),
                    self_consistency_temperature=abstention_config.get(
                        "self_consistency_temperature", 0.7
                    ),
                    position_consistent=position_consistent,
                ) | {
                    "example_id": example.example_id,
                    "domain": example.domain,
                    "label": example.label,
                    "metadata": example.metadata,
                }
            return await _judge_one(judge, example, position_consistent)

    tasks = [_run(example) for example in examples]
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=f"Judging {judge_cfg['name']}"):
        records.append(await coro)

    examples_by_id = {ex.example_id: ex for ex in examples}
    for record in records:
        example = examples_by_id[record["example_id"]]
        record["failure_type"] = classify_failure(
            example,
            record.get("final_decision", record.get("decision", "A=B")),
            confidence=record.get("confidence"),
            abstained=record.get("abstained", False),
        )

    preds = [r.get("final_decision", r["decision"]) for r in records]
    labels = [r["label"] for r in records]

    if position_consistent:
        scored = [
            (p, l)
            for p, l in zip(preds, labels)
            if p in {"A>B", "B>A"} and l in {"A>B", "B>A"}
        ]
        metric_preds = [p for p, _ in scored]
        metric_labels = [l for _, l in scored]
        primary_value = position_consistent_accuracy(metric_preds, metric_labels)
        ci = bootstrap_agreement_ci(metric_preds, metric_labels, exclude_ties=True)
        metrics = {
            "position_consistent_accuracy": primary_value,
            "agreement_rate": primary_value,
            "confidence_interval_95": ci,
            "num_examples": len(examples),
            "num_scored": len(metric_preds),
            "num_abstained": sum(1 for r in records if r.get("abstained")),
            "num_escalated": sum(1 for r in records if r.get("escalated")),
        }
    else:
        primary_value = agreement_rate(preds, labels, exclude_ties=True)
        ci = bootstrap_agreement_ci(preds, labels, exclude_ties=True)
        metrics = {
            "agreement_rate": primary_value,
            "agreement_rate_with_ties": agreement_rate(preds, labels, exclude_ties=False),
            "cohen_kappa": cohen_kappa(preds, labels),
            "confidence_interval_95": ci,
            "num_examples": len(examples),
            "num_scored": len(records),
            "num_abstained": sum(1 for r in records if r.get("abstained")),
            "num_escalated": sum(1 for r in records if r.get("escalated")),
        }

    metrics["failure_taxonomy"] = summarize_failure_taxonomy(records, examples_by_id)
    metrics["breakdown"] = _compute_breakdown(
        records, examples_by_id, position_consistent=position_consistent
    )
    metrics["prompt"] = pairwise_prompt_meta()

    return {
        "judge": judge_cfg,
        "metrics": metrics,
        "records": records,
    }


def save_results(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def load_shallow_examples(cache_dir: str | None = None) -> list[PairwiseExample]:
    from src.data.loaders import aggregate_human_majority, load_mt_bench_human

    ratings = load_mt_bench_human(cache_dir=cache_dir)
    return aggregate_human_majority(ratings)


def load_deep_examples(cache_dir: str | None = None, split: str = "gpt") -> list[PairwiseExample]:
    from src.data.loaders import load_judgebench

    return load_judgebench(split=split, cache_dir=cache_dir)


def run_pairwise_evaluation(
    judge_cfg: dict,
    examples: list[PairwiseExample],
    temperature: float = 0.0,
    position_consistent: bool = False,
    max_samples: int | None = None,
    concurrency: int = 8,
    cache: JudgeCache | None = None,
    with_abstention: bool = False,
    teacher_cfg: dict | None = None,
    abstention_config: dict | None = None,
) -> dict:
    return asyncio.run(
        run_pairwise_evaluation_async(
            judge_cfg,
            examples,
            temperature=temperature,
            position_consistent=position_consistent,
            max_samples=max_samples,
            concurrency=concurrency,
            cache=cache,
            with_abstention=with_abstention,
            teacher_cfg=teacher_cfg,
            abstention_config=abstention_config,
        )
    )
