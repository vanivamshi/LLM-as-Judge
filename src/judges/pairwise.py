from __future__ import annotations

from src.judges.cache import JudgeCache
from src.judges.prompts import PAIRWISE_PROMPT, pairwise_prompt_meta
from src.judges.providers import (
    AsyncLLMClient,
    JudgeResponse,
    LLMClient,
    build_async_client,
    parse_decision,
)


class PairwiseJudge:
    def __init__(
        self,
        client: LLMClient | AsyncLLMClient,
        model_name: str,
        temperature: float = 0.0,
        cache: JudgeCache | None = None,
    ):
        self.client = client
        self.model_name = model_name
        self.temperature = temperature
        self.cache = cache
        self.prompt_meta = pairwise_prompt_meta()

    def _build_prompt(self, question: str, response_a: str, response_b: str, swap: bool) -> tuple[str, str, str]:
        a, b = (response_b, response_a) if swap else (response_a, response_b)
        prompt = PAIRWISE_PROMPT.format(question=question, response_a=a, response_b=b)
        return prompt, a, b

    def _response_from_raw(
        self,
        *,
        raw: str,
        prompt: str,
        swap: bool,
        cached: bool,
    ) -> JudgeResponse:
        decision = parse_decision(raw)
        if swap:
            decision = _flip_decision(decision)
        return JudgeResponse(
            decision=decision,
            raw_text=raw,
            model=self.model_name,
            prompt=prompt,
            prompt_version=self.prompt_meta["prompt_version"],
            prompt_hash=self.prompt_meta["prompt_hash"],
            cached=cached,
        )

    def _cache_lookup(
        self,
        question: str,
        response_a: str,
        response_b: str,
        swap: bool,
    ) -> JudgeResponse | None:
        if not self.cache:
            return None
        key = self.cache.make_key(
            model=self.model_name,
            prompt_hash=self.prompt_meta["prompt_hash"],
            question=question,
            response_a=response_a,
            response_b=response_b,
            swap=swap,
            temperature=self.temperature,
        )
        cached = self.cache.get(key)
        if not cached:
            return None
        prompt, _, _ = self._build_prompt(question, response_a, response_b, swap)
        return self._response_from_raw(
            raw=cached["raw_text"],
            prompt=prompt,
            swap=swap,
            cached=True,
        )

    def _cache_store(
        self,
        question: str,
        response_a: str,
        response_b: str,
        swap: bool,
        raw: str,
        decision: str,
    ) -> None:
        if not self.cache:
            return
        key = self.cache.make_key(
            model=self.model_name,
            prompt_hash=self.prompt_meta["prompt_hash"],
            question=question,
            response_a=response_a,
            response_b=response_b,
            swap=swap,
            temperature=self.temperature,
        )
        self.cache.set(
            key,
            {
                "raw_text": raw,
                "decision": decision,
                "model": self.model_name,
                "prompt_version": self.prompt_meta["prompt_version"],
                "prompt_hash": self.prompt_meta["prompt_hash"],
            },
        )

    def judge(
        self,
        question: str,
        response_a: str,
        response_b: str,
        swap: bool = False,
    ) -> JudgeResponse:
        cached = self._cache_lookup(question, response_a, response_b, swap)
        if cached:
            return cached

        prompt, _, _ = self._build_prompt(question, response_a, response_b, swap)
        if not isinstance(self.client, LLMClient):
            raise TypeError("Sync judge() requires a sync LLMClient; use judge_async() instead.")
        raw = self.client.complete(prompt, temperature=self.temperature)[0]
        response = self._response_from_raw(raw=raw, prompt=prompt, swap=swap, cached=False)
        self._cache_store(question, response_a, response_b, swap, raw, response.decision)
        return response

    async def judge_async(
        self,
        question: str,
        response_a: str,
        response_b: str,
        swap: bool = False,
    ) -> JudgeResponse:
        cached = self._cache_lookup(question, response_a, response_b, swap)
        if cached:
            return cached

        prompt, _, _ = self._build_prompt(question, response_a, response_b, swap)
        if not isinstance(self.client, AsyncLLMClient):
            raise TypeError("Async judge_async() requires an AsyncLLMClient.")
        raw = (await self.client.complete(prompt, temperature=self.temperature))[0]
        response = self._response_from_raw(raw=raw, prompt=prompt, swap=swap, cached=False)
        self._cache_store(question, response_a, response_b, swap, raw, response.decision)
        return response

    def judge_position_consistent(
        self,
        question: str,
        response_a: str,
        response_b: str,
    ) -> tuple[JudgeResponse, JudgeResponse, str]:
        first = self.judge(question, response_a, response_b, swap=False)
        second = self.judge(question, response_a, response_b, swap=True)
        aggregate = _aggregate_position(first.decision, second.decision)
        return first, second, aggregate

    async def judge_position_consistent_async(
        self,
        question: str,
        response_a: str,
        response_b: str,
    ) -> tuple[JudgeResponse, JudgeResponse, str]:
        first = await self.judge_async(question, response_a, response_b, swap=False)
        second = await self.judge_async(question, response_a, response_b, swap=True)
        aggregate = _aggregate_position(first.decision, second.decision)
        return first, second, aggregate


def _flip_decision(decision: str) -> str:
    if decision == "A>B":
        return "B>A"
    if decision == "B>A":
        return "A>B"
    return "A=B"


def _aggregate_position(first: str, second: str) -> str:
    if first == second and first in {"A>B", "B>A"}:
        return first
    return "inconsistent"


def make_pairwise_judge(
    judge_cfg: dict,
    temperature: float,
    cache: JudgeCache | None,
    async_client: bool = True,
) -> PairwiseJudge:
    provider = judge_cfg["provider"]
    if async_client:
        client = build_async_client(
            provider=provider,
            model=judge_cfg["name"],
            base_url_env=judge_cfg.get("base_url_env"),
        )
    else:
        from src.judges.providers import build_client

        client = build_client(
            provider=provider,
            model=judge_cfg["name"],
            base_url_env=judge_cfg.get("base_url_env"),
        )
    return PairwiseJudge(client, judge_cfg["name"], temperature=temperature, cache=cache)
