"""Model providers behind one interface.

Two of them matter: `SimulatedCoach`, a deterministic seeded policy so the pipeline runs,
tests and replays with no network and no spend, and `OpenAICompat`, a thin httpx client for a
real endpoint when one is configured. Nothing else in the codebase knows which is answering.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from typing import Any, Callable, Optional, Protocol

from pydantic import BaseModel, ConfigDict, Field

PRICE_IN, PRICE_OUT = 0.10, 0.30


def hosted_prices() -> tuple[float, float]:
    import math
    try:
        prices = tuple(float(os.environ[key]) for key in ("COACH_PRICE_IN", "COACH_PRICE_OUT"))
    except (KeyError, ValueError) as exc:
        raise ValueError("Explicit hosted input and output prices are required") from exc
    if any(not math.isfinite(price) or price < 0 for price in prices):
        raise ValueError("Hosted prices must be finite and nonnegative")
    return prices

Policy = Callable[[str, list[dict], Optional[dict]], dict]


def estimate_tokens(text: str) -> int:
    """Char/4 heuristic: good to a few percent for English prose and JSON."""
    return max(1, round(len(text) / 4)) if text else 0


def _cost(tokens_in: int, tokens_out: int) -> float:
    return round(tokens_in * PRICE_IN / 1e6 + tokens_out * PRICE_OUT / 1e6, 6)


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    model: str = "unknown"
    latency_ms: int = 0
    cached: bool = False
    finish: str = "stop"


class Provider(Protocol):
    name: str

    def complete(self, stage: str, messages: list[dict], schema: Optional[dict] = None,
                 seed: int = 0, temperature: float = 0.0) -> Reply: ...


def _jsonish(text: str) -> str:
    """Pull the first JSON object out of a reply that may be wrapped in prose or fences."""
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    body = fence.group(1) if fence else text
    start = body.find("{")
    if start < 0:
        return text
    depth = 0
    for i, ch in enumerate(body[start:], start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return body[start:i + 1]
    return body[start:]


def parse_json(text: str) -> dict:
    """Raises ValueError so the caller can enter the repair loop instead of guessing."""
    candidate = _jsonish(text or "")
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"reply is not valid JSON ({exc.msg})") from exc
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object, got {type(data).__name__}")
    return data


class SimulatedCoach:
    """Seeded stand-in for the coach model.

    `policies[stage]` returns the object the stage must emit. Failure modes are configurable so
    the repair loop, the budget and the safety gate can be tested against a model that is
    actually unreliable — which is the situation the harness exists to survive.
    """

    name = "simulated"

    def __init__(self, policies: Optional[dict[str, Policy]] = None, model_id: str = "sim-coach-v1",
                 malformed_rate: float = 0.0, schema_break_rate: float = 0.0,
                 latency_ms: int = 0, seed: int = 0):
        self.policies: dict[str, Policy] = dict(policies or {})
        self.model_id = model_id
        self.malformed_rate = malformed_rate
        self.schema_break_rate = schema_break_rate
        self.latency_ms = latency_ms
        self.seed = seed
        self.calls: list[str] = []

    def _rng(self, stage: str, messages: list[dict]) -> random.Random:
        blob = json.dumps(messages, sort_keys=True, default=str)
        key = f"{self.seed}|{stage}|{hashlib.sha256(blob.encode()).hexdigest()[:16]}"
        return random.Random(key)

    def complete(self, stage: str, messages: list[dict], schema: Optional[dict] = None,
                 seed: int = 0, temperature: float = 0.0) -> Reply:
        self.calls.append(stage)
        started = time.perf_counter()
        if stage not in self.policies:
            raise KeyError(f"no simulated policy registered for stage {stage!r}")
        payload = self.policies[stage](stage, messages, schema)
        text = json.dumps(payload, sort_keys=True)
        rng = self._rng(stage, messages)
        roll = rng.random()
        if roll < self.malformed_rate:
            text = "Sure! Here is the plan:\n" + text[: len(text) // 2] + " …"
            finish = "truncated"
        elif roll < self.malformed_rate + self.schema_break_rate:
            broken = dict(payload)
            if broken:
                broken.pop(next(iter(sorted(broken))), None)
            text = json.dumps(broken, sort_keys=True)
            finish = "schema_mismatch"
        else:
            finish = "stop"
        prompt_text = " ".join(str(m.get("content", "")) for m in messages)
        tokens_in, tokens_out = estimate_tokens(prompt_text), estimate_tokens(text)
        return Reply(
            text=text, tokens_in=tokens_in, tokens_out=tokens_out, cost_usd=_cost(tokens_in, tokens_out),
            model=self.model_id, latency_ms=self.latency_ms or int((time.perf_counter() - started) * 1000),
            finish=finish,
        )


class OpenAICompat:
    """Minimal chat-completions client. Optional: only imported httpx when actually used."""

    name = "openai_compat"

    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None,
                 model_id: str = "gpt-4o-mini", timeout: float = 30.0):
        self.base_url = (base_url or os.environ.get("COACH_BASE_URL", "")).rstrip("/")
        self.api_key = api_key or os.environ.get("COACH_API_KEY", "")
        self.model_id = model_id
        self.timeout = timeout
        self.max_output_tokens = 4096
        if not self.base_url or not self.api_key:
            raise ValueError("OpenAICompat needs COACH_BASE_URL and COACH_API_KEY")
        self.price_in, self.price_out = hosted_prices()

    def complete(self, stage: str, messages: list[dict], schema: Optional[dict] = None,
                 seed: int = 0, temperature: float = 0.0) -> Reply:
        import httpx  # only here: the live path is an opt-in extra

        body: dict[str, Any] = {
            "model": self.model_id,
            "messages": messages,
            "temperature": temperature,
            "seed": seed,
            "max_tokens": self.max_output_tokens,
        }
        if schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema.get("title", "output"), "schema": schema,
                                "strict": True},
            }
        started = time.perf_counter()
        with httpx.Client(timeout=self.timeout) as client:
            res = client.post(
                f"{self.base_url}/chat/completions", json=body,
                headers={"Authorization": f"Bearer {self.api_key}"},
            )
            res.raise_for_status()
            data = res.json()
        choice = data["choices"][0]
        usage = data.get("usage") or {}
        tokens_in = max(0, int(usage.get("prompt_tokens") or len(json.dumps(messages).encode()) + len(json.dumps(schema).encode())))
        tokens_out = max(0, int(usage.get("completion_tokens") or self.max_output_tokens))
        return Reply(
            text=choice["message"]["content"] or "",
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            cost_usd=round((tokens_in * self.price_in + tokens_out * self.price_out) / 1e6, 6),
            model=data.get("model", self.model_id),
            latency_ms=int((time.perf_counter() - started) * 1000),
            finish=choice.get("finish_reason", "stop"),
        )
