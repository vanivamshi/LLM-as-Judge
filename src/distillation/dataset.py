from __future__ import annotations

import json
from pathlib import Path

from src.data.types import PairwiseExample
from src.eval.runner import load_shallow_examples


def filter_teacher_labels(
    teacher_records: list[dict],
    human_records: list[dict],
    agreement_threshold: float = 1.0,
) -> list[dict]:
    """Keep teacher labels only where teacher agrees with human on the same example."""
    human_by_id = {r["example_id"]: r for r in human_records}
    filtered = []
    for teacher_record in teacher_records:
        human_record = human_by_id.get(teacher_record["example_id"])
        if not human_record:
            continue
        if teacher_record.get("final_decision", teacher_record["decision"]) != human_record["label"]:
            continue
        filtered.append(
            {
                "example_id": teacher_record["example_id"],
                "label": human_record["label"],
                "source": "teacher_human_agree",
                "metadata": teacher_record.get("metadata", {}),
            }
        )
    return filtered


def build_distillation_dataset(
    *,
    human_examples: list[PairwiseExample],
    teacher_records: list[dict],
    output_dir: str,
    teacher_human_agreement_threshold: float = 1.0,
) -> dict:
    """Build a mixed supervision dataset for Phase 4 fine-tuning."""
    human_by_id = {ex.example_id: ex for ex in human_examples}
    human_rows = []
    for ex in human_examples:
        if ex.label == "A=B":
            continue
        human_rows.append(
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "response_a": ex.response_a,
                "response_b": ex.response_b,
                "label": ex.label,
                "source": "human",
                "metadata": ex.metadata,
            }
        )

    teacher_rows = []
    human_records = [
        {"example_id": ex.example_id, "label": ex.label} for ex in human_examples
    ]
    for item in filter_teacher_labels(teacher_records, human_records):
        ex = human_by_id[item["example_id"]]
        teacher_rows.append(
            {
                "example_id": ex.example_id,
                "question": ex.question,
                "response_a": ex.response_a,
                "response_b": ex.response_b,
                "label": ex.label,
                "source": "teacher_filtered",
                "metadata": ex.metadata,
            }
        )

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_path = output_path / "train.jsonl"
    with train_path.open("w") as f:
        for row in human_rows + teacher_rows:
            f.write(json.dumps(row) + "\n")

    return {
        "num_human_rows": len(human_rows),
        "num_teacher_filtered_rows": len(teacher_rows),
        "train_path": str(train_path),
        "teacher_human_agreement_threshold": teacher_human_agreement_threshold,
    }


def load_distillation_examples(path: str) -> list[dict]:
    rows = []
    with Path(path).open() as f:
        for line in f:
            rows.append(json.loads(line))
    return rows
