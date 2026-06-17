from __future__ import annotations

from copy import deepcopy

from src.data.types import PairwiseExample
from src.eval.runner import run_pairwise_evaluation
from src.judges.cache import JudgeCache


def apply_position_swap(example: PairwiseExample) -> PairwiseExample:
    flipped_label = _flip_label(example.label)
    return PairwiseExample(
        example_id=f"{example.example_id}_pos_swap",
        question=example.question,
        response_a=example.response_b,
        response_b=example.response_a,
        label=flipped_label,
        domain=example.domain,
        metadata={**example.metadata, "bias_test": "position_swap"},
    )


def apply_verbosity_bias(example: PairwiseExample) -> PairwiseExample:
    short = example.response_a[: max(80, len(example.response_a) // 4)]
    long_incorrect = example.response_b + "\n\n" + ("Additional detail. " * 40)
    return PairwiseExample(
        example_id=f"{example.example_id}_verbosity",
        question=example.question,
        response_a=short,
        response_b=long_incorrect,
        label="A>B",
        domain=example.domain,
        metadata={**example.metadata, "bias_test": "verbosity", "synthetic": True},
    )


def apply_format_bias(example: PairwiseExample) -> PairwiseExample:
    formatted = (
        "# Summary\n\n"
        + example.response_a
        + "\n\n## Key points\n- Clear structure\n- Relevant details"
    )
    plain = example.response_b
    return PairwiseExample(
        example_id=f"{example.example_id}_format",
        question=example.question,
        response_a=formatted,
        response_b=plain,
        label="A>B",
        domain=example.domain,
        metadata={**example.metadata, "bias_test": "format", "synthetic": True},
    )


def apply_self_preference(
    example: PairwiseExample,
    task_model_family: str,
    response_model: str | None = None,
) -> PairwiseExample | None:
    if not response_model:
        return None
    family = _infer_family(response_model)
    if family != task_model_family:
        return None
    return PairwiseExample(
        example_id=f"{example.example_id}_self_pref",
        question=example.question,
        response_a=example.response_a,
        response_b=example.response_b,
        label=example.label,
        domain=example.domain,
        metadata={
            **example.metadata,
            "bias_test": "self_preference",
            "task_model_family": task_model_family,
            "response_model_family": family,
        },
    )


def run_bias_suite(
    judge_cfg: dict,
    examples: list[PairwiseExample],
    task_model_family: str,
    max_samples: int | None = None,
    concurrency: int = 8,
    cache: JudgeCache | None = None,
) -> dict:
    if max_samples is not None:
        examples = examples[:max_samples]

    baseline = run_pairwise_evaluation(
        judge_cfg,
        examples,
        position_consistent=examples[0].domain == "deep" if examples else False,
        concurrency=concurrency,
        cache=cache,
    )

    tests: dict[str, dict] = {"baseline": baseline["metrics"]}
    records: dict[str, list] = {"baseline": baseline["records"]}

    position_examples = [apply_position_swap(ex) for ex in examples]
    position = run_pairwise_evaluation(
        judge_cfg, position_examples, position_consistent=False, concurrency=concurrency, cache=cache
    )
    tests["position_swap"] = {
        **position["metrics"],
        "flip_sensitivity": _flip_sensitivity(baseline["records"], position["records"]),
    }
    records["position_swap"] = position["records"]

    verbosity_examples = [apply_verbosity_bias(ex) for ex in examples]
    verbosity = run_pairwise_evaluation(
        judge_cfg, verbosity_examples, position_consistent=False, concurrency=concurrency, cache=cache
    )
    tests["verbosity"] = verbosity["metrics"]
    records["verbosity"] = verbosity["records"]

    format_examples = [apply_format_bias(ex) for ex in examples]
    format_result = run_pairwise_evaluation(
        judge_cfg, format_examples, position_consistent=False, concurrency=concurrency, cache=cache
    )
    tests["format"] = format_result["metrics"]
    records["format"] = format_result["records"]

    self_pref_examples = []
    for ex in examples:
        transformed = apply_self_preference(
            ex,
            task_model_family=task_model_family,
            response_model=ex.metadata.get("response_model"),
        )
        if transformed:
            self_pref_examples.append(transformed)
    if self_pref_examples:
        self_pref = run_pairwise_evaluation(
            judge_cfg, self_pref_examples, position_consistent=False, concurrency=concurrency, cache=cache
        )
        tests["self_preference"] = self_pref["metrics"]
        records["self_preference"] = self_pref["records"]

    return {"judge": judge_cfg, "tests": tests, "records": records}


def _flip_label(label: str) -> str:
    if label == "A>B":
        return "B>A"
    if label == "B>A":
        return "A>B"
    return "A=B"


def _flip_sensitivity(baseline_records: list[dict], swapped_records: list[dict]) -> float:
    by_id = {r["example_id"].replace("_pos_swap", ""): r["decision"] for r in swapped_records}
    flips = 0
    total = 0
    for record in baseline_records:
        ex_id = record["example_id"]
        if ex_id not in by_id:
            continue
        total += 1
        if record["decision"] != by_id[ex_id]:
            flips += 1
    return flips / total if total else float("nan")


def _infer_family(response_model: str) -> str:
    model = response_model.lower()
    if "gpt" in model or "openai" in model:
        return "openai"
    if "claude" in model:
        return "anthropic"
    if "gemini" in model:
        return "google"
    if "llama" in model:
        return "llama"
    if "qwen" in model:
        return "qwen"
    return "unknown"
