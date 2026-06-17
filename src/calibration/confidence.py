from __future__ import annotations

import asyncio
import inspect
from collections import Counter

from src.eval.metrics import brier_score
from src.judges.pairwise import PairwiseJudge
from src.judges.providers import AsyncLLMClient, LLMClient, parse_decision


async def _client_complete(judge: PairwiseJudge, prompt: str, temperature: float, n: int) -> list[str]:
    client = judge.client
    if isinstance(client, AsyncLLMClient):
        return await client.complete(prompt, temperature=temperature, n=n)
    if inspect.iscoroutinefunction(getattr(client, "complete", None)):
        return await client.complete(prompt, temperature=temperature, n=n)
    return await asyncio.to_thread(client.complete, prompt, temperature, n)


async def self_consistency_confidence(
    judge: PairwiseJudge,
    question: str,
    response_a: str,
    response_b: str,
    n_samples: int = 5,
    temperature: float = 0.7,
) -> dict:
    from src.judges.prompts import PAIRWISE_PROMPT

    formatted = PAIRWISE_PROMPT.format(
        question=question,
        response_a=response_a,
        response_b=response_b,
    )
    raw_samples = await _client_complete(judge, formatted, temperature, n_samples)
    decisions = [parse_decision(text) for text in raw_samples]
    counts = Counter(decisions)
    top_decision, top_count = counts.most_common(1)[0]
    confidence = top_count / len(decisions)
    return {
        "decisions": decisions,
        "top_decision": top_decision,
        "confidence": confidence,
        "variance": 1.0 - confidence,
    }


def reliability_bins(probabilities: list[float], labels: list[int], n_bins: int = 10) -> list[dict]:
    if not probabilities:
        return []
    bins = [[] for _ in range(n_bins)]
    for prob, label in zip(probabilities, labels):
        idx = min(int(prob * n_bins), n_bins - 1)
        bins[idx].append((prob, label))

    summary = []
    for i, bucket in enumerate(bins):
        if not bucket:
            continue
        probs = [p for p, _ in bucket]
        ys = [y for _, y in bucket]
        summary.append(
            {
                "bin": i,
                "count": len(bucket),
                "mean_confidence": sum(probs) / len(probs),
                "empirical_accuracy": sum(ys) / len(ys),
            }
        )
    return summary


def evaluate_calibration(records: list[dict]) -> dict:
    probabilities = []
    labels = []
    for record in records:
        if "confidence" not in record or record.get("label") not in {"A>B", "B>A"}:
            continue
        pred = record.get("top_decision", record.get("decision"))
        if pred not in {"A>B", "B>A"}:
            continue
        probabilities.append(record["confidence"])
        labels.append(1 if pred == record["label"] else 0)
    return {
        "brier_score": brier_score(probabilities, labels),
        "reliability_bins": reliability_bins(probabilities, labels),
        "num_scored": len(labels),
    }
