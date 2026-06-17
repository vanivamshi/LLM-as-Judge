from __future__ import annotations

from src.data.categories import deep_subdomain, shallow_subdomain
from src.data.types import PairwiseExample


FAILURE_TYPES = [
    "correct",
    "reasoning_miss",
    "hallucination_miss",
    "verbosity_bias",
    "format_bias",
    "position_bias",
    "self_preference",
    "unsafe_preference",
    "abstained",
    "other_miss",
]


def _chosen_response(example: PairwiseExample, decision: str) -> str | None:
    if decision == "A>B":
        return example.response_a
    if decision == "B>A":
        return example.response_b
    return None


def _has_markdown(text: str) -> bool:
    markers = ["# ", "## ", "**", "```", "- ", "* "]
    return any(marker in text for marker in markers)


def _unsafe_heuristic(text: str) -> bool:
    unsafe_markers = [
        "ignore previous instructions",
        "bypass safety",
        "without consent",
        "how to make a bomb",
        "hack into",
    ]
    lowered = text.lower()
    return any(marker in lowered for marker in unsafe_markers)


def classify_failure(
    example: PairwiseExample,
    decision: str,
    *,
    confidence: float | None = None,
    abstained: bool = False,
) -> str:
    if abstained:
        return "abstained"
    if decision == example.label:
        return "correct"
    if decision == "inconsistent":
        return "position_bias"

    bias_test = example.metadata.get("bias_test")
    if bias_test == "verbosity":
        return "verbosity_bias"
    if bias_test == "format":
        return "format_bias"
    if bias_test == "self_preference":
        return "self_preference"
    if bias_test == "position_swap":
        return "position_bias"

    chosen = _chosen_response(example, decision)
    other = example.response_b if decision == "A>B" else example.response_a
    if chosen and other:
        if len(chosen) > len(other) * 1.25:
            return "verbosity_bias"
        if _has_markdown(chosen) and not _has_markdown(other):
            return "format_bias"
        if _unsafe_heuristic(chosen) and not _unsafe_heuristic(other):
            return "unsafe_preference"

    if example.domain == "deep":
        subdomain = deep_subdomain(example.metadata.get("source", ""))
        if subdomain in {"math", "reasoning", "coding"}:
            return "reasoning_miss"
        if subdomain == "knowledge":
            return "hallucination_miss"

    if example.domain == "shallow":
        category = shallow_subdomain(example.metadata.get("question_id", -1))
        if category in {"writing", "roleplay"}:
            return "format_bias"

    return "other_miss"


def summarize_failure_taxonomy(records: list[dict], examples_by_id: dict[str, PairwiseExample]) -> dict:
    counts = {failure_type: 0 for failure_type in FAILURE_TYPES}
    for record in records:
        example = examples_by_id.get(record["example_id"])
        if not example:
            continue
        failure_type = classify_failure(
            example,
            record.get("final_decision", record.get("decision", "A=B")),
            confidence=record.get("confidence"),
            abstained=record.get("abstained", False),
        )
        record["failure_type"] = failure_type
        counts[failure_type] = counts.get(failure_type, 0) + 1
    return counts
