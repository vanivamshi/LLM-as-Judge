from src.eval.failures import classify_failure
from src.eval.metrics import agreement_rate, bootstrap_agreement_ci, human_human_ceiling
from src.data.types import HumanRating, PairwiseExample
from src.judges.prompts import pairwise_prompt_meta, prompt_hash, PAIRWISE_PROMPT


def test_winner_to_decision():
    from src.eval.metrics import winner_to_decision

    assert winner_to_decision("model_a") == "A>B"
    assert winner_to_decision("model_b") == "B>A"
    assert winner_to_decision("tie") == "A=B"


def test_agreement_rate_excludes_ties():
    preds = ["A>B", "B>A", "A>B"]
    labels = ["A>B", "A>B", "A=B"]
    assert agreement_rate(preds, labels, exclude_ties=True) == 0.5


def test_human_human_ceiling_on_synthetic_ratings():
    ratings = [
        HumanRating("1", 1, "m1", "m2", 1, "a1", "model_a", "q", "a", "b"),
        HumanRating("2", 1, "m1", "m2", 1, "a2", "model_a", "q", "a", "b"),
        HumanRating("3", 1, "m1", "m2", 1, "a3", "model_b", "q", "a", "b"),
    ]
    result = human_human_ceiling(ratings)
    assert result["num_annotator_pairs"] == 3
    assert 0.0 <= result["agreement_rate"] <= 1.0


def test_bootstrap_ci_bounds():
    preds = ["A>B"] * 8 + ["B>A"] * 2
    labels = ["A>B"] * 7 + ["B>A"] * 3
    ci = bootstrap_agreement_ci(preds, labels, n_bootstrap=200, seed=0)
    assert ci["lower"] <= agreement_rate(preds, labels) <= ci["upper"]


def test_prompt_hash_stable():
    meta = pairwise_prompt_meta()
    assert meta["prompt_version"] == "1.0.0"
    assert meta["prompt_hash"] == prompt_hash(PAIRWISE_PROMPT)
    assert len(meta["prompt_hash"]) == 64


def test_failure_taxonomy_reasoning_miss():
    example = PairwiseExample(
        example_id="x",
        question="q",
        response_a="a",
        response_b="b",
        label="A>B",
        domain="deep",
        metadata={"source": "livebench-math-algebra"},
    )
    assert classify_failure(example, "B>A") == "reasoning_miss"


def test_failure_taxonomy_verbosity_bias():
    example = PairwiseExample(
        example_id="x",
        question="q",
        response_a="short",
        response_b="b" * 500,
        label="A>B",
        domain="shallow",
        metadata={"bias_test": "verbosity", "question_id": 81},
    )
    assert classify_failure(example, "B>A") == "verbosity_bias"
