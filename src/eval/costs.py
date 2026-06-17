"""Rough cost/latency estimates for the write-up table (Phase 6)."""

from __future__ import annotations

# USD per 1,000 pairwise evaluations (approximate)
COST_PER_1K = {
    "gemini-2.0-flash-lite": {"usd": 0.05, "latency_ms": 350, "hosting": "google-api"},
    "gemini-2.0-flash": {"usd": 0.15, "latency_ms": 800, "hosting": "google-api"},
    "qwen2.5-7b-instruct": {"usd": 0.10, "latency_ms": 400, "hosting": "self-hosted vLLM"},
    "Qwen/Qwen2.5-7B-Instruct": {"usd": 0.10, "latency_ms": 400, "hosting": "self-hosted vLLM"},
    "llama-3.1-8b-instruct": {"usd": 0.10, "latency_ms": 450, "hosting": "self-hosted vLLM"},
    "meta-llama/Llama-3.1-8B-Instruct": {"usd": 0.10, "latency_ms": 450, "hosting": "self-hosted vLLM"},
    "claude-sonnet-4-20250514": {"usd": 3.00, "latency_ms": 1200, "hosting": "anthropic-api"},
    "gpt-4.1": {"usd": 5.00, "latency_ms": 1500, "hosting": "openai-api"},
    "gpt-4o-mini": {"usd": 0.30, "latency_ms": 600, "hosting": "openai-api"},
    "human": {"usd": 2000.00, "latency_ms": 300_000, "hosting": "crowd/expert"},
}


def estimate_table(judges: list[str]) -> list[dict]:
    rows = []
    for judge in judges:
        info = COST_PER_1K.get(judge, {"usd": None, "latency_ms": None, "hosting": "unknown"})
        rows.append({"judge": judge, **info})
    rows.append(COST_PER_1K["human"] | {"judge": "human"})
    return rows
