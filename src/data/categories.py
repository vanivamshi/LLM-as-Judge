from __future__ import annotations

import json
import urllib.request
from pathlib import Path

DEFAULT_CATEGORIES_PATH = Path(__file__).resolve().parents[2] / "data" / "mt_bench_categories.json"
FASTCHAT_QUESTIONS_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl"
)


def download_mt_bench_categories(path: str | Path | None = None) -> Path:
    """Download MT-Bench question_id → category mapping from FastChat."""
    categories_path = Path(path) if path else DEFAULT_CATEGORIES_PATH
    categories_path.parent.mkdir(parents=True, exist_ok=True)

    mapping: dict[str, str] = {}
    with urllib.request.urlopen(FASTCHAT_QUESTIONS_URL, timeout=30) as response:
        for line in response:
            row = json.loads(line)
            mapping[str(row["question_id"])] = row["category"]

    with categories_path.open("w") as f:
        json.dump(mapping, f, indent=2)

    return categories_path


def load_mt_bench_categories(path: str | Path | None = None) -> dict[int, str]:
    categories_path = Path(path) if path else DEFAULT_CATEGORIES_PATH
    if not categories_path.exists():
        download_mt_bench_categories(categories_path)
    with categories_path.open() as f:
        raw = json.load(f)
    return {int(k): v for k, v in raw.items()}


def shallow_subdomain(question_id: int, categories: dict[int, str] | None = None) -> str:
    categories = categories or load_mt_bench_categories()
    return categories.get(question_id, "unknown")


def deep_subdomain(source: str) -> str:
    source_lower = source.lower()
    if "livecodebench" in source_lower or source_lower.startswith("lcb"):
        return "coding"
    if "livebench" in source_lower and "math" in source_lower:
        return "math"
    if "livebench" in source_lower:
        return "reasoning"
    if "mmlu-pro" in source_lower:
        return "knowledge"
    if "math" in source_lower:
        return "math"
    if "code" in source_lower or "coding" in source_lower:
        return "coding"
    if "reason" in source_lower:
        return "reasoning"
    return "other"
