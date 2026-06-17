from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.data.types import HumanRating


DECISIONS = ["A>B", "B>A", "A=B"]


def winner_to_decision(winner: str) -> str:
    if winner == "model_a":
        return "A>B"
    if winner == "model_b":
        return "B>A"
    return "A=B"


def decision_to_winner(decision: str) -> str:
    if decision == "A>B":
        return "model_a"
    if decision == "B>A":
        return "model_b"
    return "tie"


def agreement_rate(
    preds: list[str],
    labels: list[str],
    exclude_ties: bool = True,
) -> float:
    if len(preds) != len(labels):
        raise ValueError("preds and labels must have the same length")
    pairs = [(p, l) for p, l in zip(preds, labels) if p in {"A>B", "B>A", "A=B"}]
    if exclude_ties:
        pairs = [(p, l) for p, l in pairs if l != "A=B" and p != "A=B"]
    if not pairs:
        return float("nan")
    correct = sum(1 for p, l in pairs if p == l)
    return correct / len(pairs)


def cohen_kappa(preds: list[str], labels: list[str]) -> float:
    pairs = [(p, l) for p, l in zip(preds, labels) if l != "A=B"]
    if len(pairs) < 2:
        return float("nan")
    y_pred = [p for p, _ in pairs]
    y_true = [l for _, l in pairs]
    return float(cohen_kappa_score(y_true, y_pred, labels=["A>B", "B>A"]))


def spearman_correlation(pred_scores: list[float], label_scores: list[float]) -> float:
    from scipy.stats import spearmanr

    if len(pred_scores) < 2:
        return float("nan")
    rho, _ = spearmanr(pred_scores, label_scores)
    return float(rho)


def position_consistent_accuracy(aggregates: list[str], labels: list[str]) -> float:
    pairs = [
        (agg, label)
        for agg, label in zip(aggregates, labels)
        if agg in {"A>B", "B>A"} and label in {"A>B", "B>A"}
    ]
    if not pairs:
        return float("nan")
    correct = sum(1 for agg, label in pairs if agg == label)
    return correct / len(pairs)


def brier_score(probabilities: list[float], labels: list[int]) -> float:
    if not probabilities:
        return float("nan")
    probs = np.asarray(probabilities, dtype=float)
    ys = np.asarray(labels, dtype=float)
    return float(np.mean((probs - ys) ** 2))


def bootstrap_agreement_ci(
    preds: list[str],
    labels: list[str],
    *,
    exclude_ties: bool = True,
    n_bootstrap: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    pairs = [(p, l) for p, l in zip(preds, labels)]
    if exclude_ties:
        pairs = [(p, l) for p, l in pairs if l != "A=B" and p != "A=B"]
    if len(pairs) < 2:
        return {"lower": float("nan"), "upper": float("nan"), "n_bootstrap": 0}

    rng = np.random.default_rng(seed)
    scores = []
    n = len(pairs)
    for _ in range(n_bootstrap):
        sample_idx = rng.integers(0, n, size=n)
        sample = [pairs[i] for i in sample_idx]
        correct = sum(1 for p, l in sample if p == l)
        scores.append(correct / len(sample))

    lower = float(np.quantile(scores, alpha / 2))
    upper = float(np.quantile(scores, 1 - alpha / 2))
    return {"lower": lower, "upper": upper, "n_bootstrap": n_bootstrap}


def human_human_ceiling(ratings: list[HumanRating]) -> dict:
    grouped: dict[tuple, list[HumanRating]] = defaultdict(list)
    for rating in ratings:
        key = (rating.question_id, rating.model_a, rating.model_b, rating.turn)
        grouped[key].append(rating)

    pairwise_preds: list[str] = []
    pairwise_labels: list[str] = []
    groups_with_multiple = 0

    for group in grouped.values():
        if len(group) < 2:
            continue
        groups_with_multiple += 1
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                pairwise_preds.append(winner_to_decision(group[i].winner))
                pairwise_labels.append(winner_to_decision(group[j].winner))

    return {
        "num_ratings": len(ratings),
        "num_comparisons": len(grouped),
        "num_multi_annotator_comparisons": groups_with_multiple,
        "num_annotator_pairs": len(pairwise_preds),
        "agreement_rate": agreement_rate(pairwise_preds, pairwise_labels, exclude_ties=True),
        "agreement_rate_with_ties": agreement_rate(pairwise_preds, pairwise_labels, exclude_ties=False),
        "cohen_kappa": cohen_kappa(pairwise_preds, pairwise_labels),
    }
