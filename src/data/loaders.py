from __future__ import annotations

from collections import defaultdict

from datasets import load_dataset

from src.data.types import HumanRating, PairwiseExample
from src.data.categories import load_mt_bench_categories


def conversation_to_text(conversation: list[dict]) -> tuple[str, str]:
    """Return (question_text, final_assistant_response) for the given turn."""
    user_msgs = [m["content"] for m in conversation if m["role"] == "user"]
    assistant_msgs = [m["content"] for m in conversation if m["role"] == "assistant"]
    question = user_msgs[-1] if user_msgs else ""
    response = assistant_msgs[-1] if assistant_msgs else ""
    return question, response


def load_mt_bench_human(cache_dir: str | None = None) -> list[HumanRating]:
    ds = load_dataset("lmsys/mt_bench_human_judgments", split="human", cache_dir=cache_dir)
    ratings: list[HumanRating] = []
    for row in ds:
        question_a, response_a = conversation_to_text(row["conversation_a"])
        question_b, response_b = conversation_to_text(row["conversation_b"])
        question = question_a or question_b
        ratings.append(
            HumanRating(
                example_id=f"{row['question_id']}_{row['model_a']}_{row['model_b']}_t{row['turn']}_{row['judge']}",
                question_id=row["question_id"],
                model_a=row["model_a"],
                model_b=row["model_b"],
                turn=row["turn"],
                annotator=row["judge"],
                winner=row["winner"],
                question=question,
                response_a=response_a,
                response_b=response_b,
            )
        )
    return ratings


def aggregate_human_majority(ratings: list[HumanRating]) -> list[PairwiseExample]:
    grouped: dict[tuple, list[HumanRating]] = defaultdict(list)
    for rating in ratings:
        key = (rating.question_id, rating.model_a, rating.model_b, rating.turn)
        grouped[key].append(rating)

    examples: list[PairwiseExample] = []
    categories = load_mt_bench_categories()
    for key, group in grouped.items():
        votes_a = sum(1 for r in group if r.winner == "model_a")
        votes_b = sum(1 for r in group if r.winner == "model_b")
        votes_tie = sum(1 for r in group if r.winner == "tie")
        if votes_a > votes_b and votes_a > votes_tie:
            label = "A>B"
        elif votes_b > votes_a and votes_b > votes_tie:
            label = "B>A"
        else:
            label = "A=B"

        ref = group[0]
        examples.append(
            PairwiseExample(
                example_id=f"{key[0]}_{key[1]}_{key[2]}_t{key[3]}",
                question=ref.question,
                response_a=ref.response_a,
                response_b=ref.response_b,
                label=label,
                domain="shallow",
                metadata={
                    "question_id": ref.question_id,
                    "model_a": ref.model_a,
                    "model_b": ref.model_b,
                    "turn": ref.turn,
                    "category": categories.get(ref.question_id, "unknown"),
                    "num_annotators": len(group),
                    "votes": {"model_a": votes_a, "model_b": votes_b, "tie": votes_tie},
                },
            )
        )
    return examples


def load_judgebench(split: str = "gpt", cache_dir: str | None = None) -> list[PairwiseExample]:
    ds = load_dataset("ScalerLab/JudgeBench", split=split, cache_dir=cache_dir)
    examples: list[PairwiseExample] = []
    for row in ds:
        examples.append(
            PairwiseExample(
                example_id=row["pair_id"],
                question=row["question"],
                response_a=row["response_A"],
                response_b=row["response_B"],
                label=row["label"],
                domain="deep",
                metadata={
                    "source": row["source"],
                    "subdomain": row["source"].split("-")[0] if row["source"] else "other",
                    "response_model": row["response_model"],
                    "original_id": row["original_id"],
                },
            )
        )
    return examples
