from __future__ import annotations

import hashlib

PAIRWISE_PROMPT_VERSION = "1.0.0"
RUBRIC_PROMPT_VERSION = "1.0.0"

PAIRWISE_PROMPT = """You are an impartial evaluator comparing two assistant responses to the same user question.

Evaluate which response is better based on:
- Instruction following
- Factual correctness and logical soundness
- Helpfulness, clarity, and relevance

User question:
{question}

Response A:
{response_a}

Response B:
{response_b}

Return JSON only:
{{"decision": "A>B" | "B>A" | "A=B", "reasoning": "<brief explanation>"}}
"""

RUBRIC_PROMPT = """You are an impartial evaluator scoring a single assistant response.

User question:
{question}

Response:
{response}

Score each dimension from 1 (poor) to 5 (excellent):
- instruction_following
- correctness
- helpfulness
- clarity

Return JSON only:
{{
  "instruction_following": <int>,
  "correctness": <int>,
  "helpfulness": <int>,
  "clarity": <int>,
  "overall": <int>,
  "reasoning": "<brief explanation>"
}}
"""


def prompt_hash(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def pairwise_prompt_meta() -> dict[str, str]:
    return {
        "prompt_name": "pairwise",
        "prompt_version": PAIRWISE_PROMPT_VERSION,
        "prompt_hash": prompt_hash(PAIRWISE_PROMPT),
    }


def rubric_prompt_meta() -> dict[str, str]:
    return {
        "prompt_name": "rubric",
        "prompt_version": RUBRIC_PROMPT_VERSION,
        "prompt_hash": prompt_hash(RUBRIC_PROMPT),
    }
