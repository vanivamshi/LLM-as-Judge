from __future__ import annotations

import hashlib
import json
from pathlib import Path


class JudgeCache:
    """Disk cache for judge decisions keyed by model + prompt + inputs."""

    def __init__(self, cache_dir: str, enabled: bool = True):
        self.enabled = enabled
        self.cache_dir = Path(cache_dir) / "judge_results"
        if self.enabled:
            self.cache_dir.mkdir(parents=True, exist_ok=True)

    def make_key(
        self,
        *,
        model: str,
        prompt_hash: str,
        question: str,
        response_a: str,
        response_b: str,
        swap: bool,
        temperature: float,
    ) -> str:
        payload = json.dumps(
            {
                "model": model,
                "prompt_hash": prompt_hash,
                "question": question,
                "response_a": response_a,
                "response_b": response_b,
                "swap": swap,
                "temperature": temperature,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _path(self, key: str) -> Path:
        return self.cache_dir / f"{key}.json"

    def get(self, key: str) -> dict | None:
        if not self.enabled:
            return None
        path = self._path(key)
        if not path.exists():
            return None
        with path.open() as f:
            return json.load(f)

    def set(self, key: str, value: dict) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        with path.open("w") as f:
            json.dump(value, f, indent=2)
