from __future__ import annotations

from dataclasses import dataclass

from src.calibration.confidence import self_consistency_confidence
from src.judges.pairwise import PairwiseJudge


@dataclass
class AbstentionDecision:
    abstain: bool
    reason: str | None
    route_to: str
    confidence: float | None = None


def should_abstain(
    *,
    decision: str,
    confidence: float | None,
    confidence_threshold: float,
    require_position_consistency: bool,
) -> AbstentionDecision:
    if require_position_consistency and decision == "inconsistent":
        return AbstentionDecision(
            abstain=True,
            reason="position_inconsistent",
            route_to="teacher",
            confidence=confidence,
        )
    if confidence is not None and confidence < confidence_threshold:
        return AbstentionDecision(
            abstain=True,
            reason="low_confidence",
            route_to="teacher",
            confidence=confidence,
        )
    if decision == "A=B":
        return AbstentionDecision(
            abstain=True,
            reason="tie",
            route_to="human",
            confidence=confidence,
        )
    return AbstentionDecision(abstain=False, reason=None, route_to="none", confidence=confidence)


async def judge_with_abstention(
    *,
    small_judge: PairwiseJudge,
    teacher_judge: PairwiseJudge | None,
    question: str,
    response_a: str,
    response_b: str,
    confidence_threshold: float,
    self_consistency_samples: int,
    self_consistency_temperature: float,
    position_consistent: bool,
) -> dict:
    prompt_version = small_judge.prompt_meta["prompt_version"]
    prompt_hash = small_judge.prompt_meta["prompt_hash"]

    if position_consistent:
        first, second, aggregate = await small_judge.judge_position_consistent_async(
            question, response_a, response_b
        )
        sc = await self_consistency_confidence(
            small_judge,
            question,
            response_a,
            response_b,
            n_samples=self_consistency_samples,
            temperature=self_consistency_temperature,
        )
        abstention = should_abstain(
            decision=aggregate,
            confidence=sc["confidence"],
            confidence_threshold=confidence_threshold,
            require_position_consistency=True,
        )
        result = {
            "decision": aggregate,
            "trial_a": first.decision,
            "trial_b": second.decision,
            "confidence": sc["confidence"],
            "self_consistency": sc,
            "abstained": abstention.abstain,
            "abstention_reason": abstention.reason,
            "route_to": abstention.route_to,
            "escalated": False,
            "final_decision": aggregate,
            "judge_used": small_judge.model_name,
            "prompt_version": prompt_version,
            "prompt_hash": prompt_hash,
        }
    else:
        judged = await small_judge.judge_async(question, response_a, response_b)
        sc = await self_consistency_confidence(
            small_judge,
            question,
            response_a,
            response_b,
            n_samples=self_consistency_samples,
            temperature=self_consistency_temperature,
        )
        abstention = should_abstain(
            decision=judged.decision,
            confidence=sc["confidence"],
            confidence_threshold=confidence_threshold,
            require_position_consistency=False,
        )
        result = {
            "decision": judged.decision,
            "confidence": sc["confidence"],
            "self_consistency": sc,
            "abstained": abstention.abstain,
            "abstention_reason": abstention.reason,
            "route_to": abstention.route_to,
            "escalated": False,
            "final_decision": judged.decision,
            "judge_used": small_judge.model_name,
            "prompt_version": prompt_version,
            "prompt_hash": prompt_hash,
        }

    if abstention.abstain and abstention.route_to == "teacher" and teacher_judge is not None:
        escalated = await teacher_judge.judge_async(question, response_a, response_b)
        result["escalated"] = True
        result["final_decision"] = escalated.decision
        result["teacher_decision"] = escalated.decision
        result["judge_used"] = teacher_judge.model_name
    elif abstention.abstain and abstention.route_to == "human":
        result["final_decision"] = "HUMAN_REVIEW"

    return result
