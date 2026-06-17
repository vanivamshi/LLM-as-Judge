from src.judges.cache import JudgeCache
from src.judges.pairwise import PairwiseJudge
from src.judges.providers import AsyncLLMClient


class StubAsyncClient(AsyncLLMClient):
    def __init__(self):
        self.calls = 0

    async def complete(self, prompt: str, temperature: float = 0.0, n: int = 1) -> list[str]:
        self.calls += 1
        return ['{"decision": "A>B", "reasoning": "stub"}']


async def test_judge_cache_prevents_duplicate_calls(tmp_path):
    cache = JudgeCache(str(tmp_path), enabled=True)
    client = StubAsyncClient()
    judge = PairwiseJudge(client, "test-model", cache=cache)

    first = await judge.judge_async("question", "response a long answer here", "short")
    second = await judge.judge_async("question", "response a long answer here", "short")

    assert not first.cached
    assert second.cached
    assert first.decision == second.decision
    assert client.calls == 1
