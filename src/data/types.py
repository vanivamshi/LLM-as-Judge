from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PairwiseExample:
    example_id: str
    question: str
    response_a: str
    response_b: str
    label: str  # "A>B", "B>A", or "A=B"
    domain: str  # "shallow" or "deep"
    metadata: dict


@dataclass(frozen=True)
class HumanRating:
    example_id: str
    question_id: int
    model_a: str
    model_b: str
    turn: int
    annotator: str
    winner: str  # model_a, model_b, tie
    question: str
    response_a: str
    response_b: str
