"""The runtime every agent call goes through: typed output, bounded repair, cache, budget, trace.

Three properties are load-bearing:

1. A stage is not finished until its reply validates against a JSON schema. The repair loop is
   bounded, so a model that cannot produce a valid plan fails loudly instead of inventing one.
2. Every reply is cached by (stage, messages, schema, seed, model, temperature). Re-running the
   same decision costs nothing and returns the same bytes, which is what makes replay a real test.
3. Spend is recorded per call and gated by a budget, before the commit rather than after the invoice.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Type

from pydantic import BaseModel, ValidationError

from ..store.cache import cache_key, fingerprint
from ..store.db import Database
from .budget import Budget
from .llm import Provider, Reply, parse_json
from .trace import Tracer, messages_sha, sha


class ModelRepairFailed(RuntimeError):
    """The model could not produce schema-valid output within the repair budget."""

    def __init__(self, stage: str, attempts: int, last_error: str, raw: str = ""):
        self.stage, self.attempts, self.last_error, self.raw = stage, attempts, last_error, raw
        super().__init__(f"{stage}: {attempts} attempt(s) failed validation; last error: {last_error}")


@dataclass
class Outcome:
    obj: BaseModel
    raw: str
    stage: str
    model: str
    tokens_in: int
    tokens_out: int
    cost_usd: float
    latency_ms: int
    repair_passes: int
    cached: bool
    trace_id: str
    error: Optional[str] = None

    def meta(self) -> dict:
        return {
            "stage": self.stage, "model": self.model, "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out, "cost_usd": round(self.cost_usd, 6),
            "latency_ms": self.latency_ms, "repair_passes": self.repair_passes,
            "cached": self.cached, "trace_id": self.trace_id,
            "fingerprint": fingerprint(self.obj.model_dump(mode="json")),
        }


@dataclass
class Runtime:
    db: Database
    provider: Provider
    tracer: Optional[Tracer] = None
    budget: Optional[Budget] = None
    seed: int = 0
    temperature: float = 0.0
    routing: dict[str, str] = field(default_factory=dict)  # stage -> provider name
    providers: dict[str, Provider] = field(default_factory=dict)
    cache_enabled: bool = True
    max_repairs: int = 2
    trace_id: Optional[str] = None

    def __post_init__(self) -> None:
        self.providers = self.providers or {self.provider.name: self.provider}
        if self.tracer is not None and self.trace_id is None:
            self.trace_id = self.tracer.trace_id
        self.stats: dict[str, int] = {"calls": 0, "cache_hits": 0, "repairs": 0, "failures": 0}

    # ------------------------------------------------------------------ provider choice
    def _provider_for(self, stage: str) -> tuple[str, Provider]:
        name = self.routing.get(stage, self.provider.name)
        if name not in self.providers:
            raise KeyError(f"stage {stage!r} routed to unknown provider {name!r}")
        return name, self.providers[name]

    def _repair_prompt(self, stage: str, schema: dict, error: str) -> str:
        return (
            f"Your previous reply for stage '{stage}' was rejected: {error}\n"
            "Reply again with ONLY a single JSON object, no prose, no code fence, that validates "
            "against this schema:\n"
            + json.dumps(schema, sort_keys=True)
        )

    # ------------------------------------------------------------------ the call
    def json_call(self, stage: str, messages: list[dict], model_cls: Type[BaseModel],
                  max_repairs: Optional[int] = None, seed: Optional[int] = None,
                  temperature: Optional[float] = None) -> Outcome:
        schema_full = model_cls.model_json_schema()
        schema_name = schema_full.get("title", model_cls.__name__)
        repairs_allowed = self.max_repairs if max_repairs is None else max_repairs
        use_seed = self.seed if seed is None else seed
        use_temp = self.temperature if temperature is None else temperature
        work = list(messages)
        last_error = ""
        raw = ""
        attempts = 0

        for attempt in range(repairs_allowed + 1):
            attempts = attempt + 1
            provider_name, provider = self._provider_for(stage)
            identity = provider_name + ":" + getattr(provider, "model_id", provider_name) + ":" + fingerprint(getattr(provider, "base_url", ""))
            key = cache_key(stage, work, schema_name + fingerprint(schema_full), use_seed,
                            identity, use_temp)
            reply: Optional[Reply] = None
            if self.cache_enabled:
                stored = self.db.cache_get(key)
                if stored is not None:
                    reply = Reply(**stored)
                    reply.cached = True
                    self.db.bump_cache_hits()
                    self.stats["cache_hits"] += 1
            if reply is None:
                if self.budget is not None:
                    from .budget import BudgetExceeded
                    from .llm import PRICE_IN, PRICE_OUT
                    input_bound = len(json.dumps(work).encode("utf-8")) + len(json.dumps(schema_full).encode("utf-8"))
                    reserve = input_bound * getattr(provider, "price_in", PRICE_IN) / 1e6 + getattr(provider, "max_output_tokens", 4096) * getattr(provider, "price_out", PRICE_OUT) / 1e6
                    if self.budget.hard and self.budget.would_exceed(reserve):
                        self.budget.blocked = reserve
                        self.budget.over_cap = True
                        raise BudgetExceeded(self.budget.spent + reserve, self.budget.max_usd, stage)
                started = time.perf_counter()
                reply = provider.complete(stage, work, schema=schema_full, seed=use_seed,
                                          temperature=use_temp)
                if reply.latency_ms == 0:
                    reply.latency_ms = int((time.perf_counter() - started) * 1000)
                if self.cache_enabled:
                    self.db.cache_put(key, stage, reply.model_dump(mode="json"),
                                      tokens_in=reply.tokens_in, tokens_out=reply.tokens_out,
                                      cost_usd=reply.cost_usd)
            raw = reply.text
            self.stats["calls"] += 1
            if self.budget is not None:
                # The cap guards money actually moved, so a cache hit is charged what it cost to
                # fetch — nothing. The recorded price still travels with the outcome, because two
                # arms of an eval must be comparable when one of them is running warm.
                self.budget.add(0.0 if reply.cached else reply.cost_usd, stage)

            error: Optional[str] = None
            obj: Optional[BaseModel] = None
            parsed: Optional[dict] = None
            try:
                parsed = parse_json(reply.text)
                obj = model_cls.model_validate(parsed)
            except (ValueError, ValidationError) as exc:
                error = str(exc)[:400]

            if self.tracer is not None:
                self.tracer.record(
                    "model_call", stage=stage, provider=provider_name, model=reply.model,
                    cache_key=key,
                    messages=work, messages_sha=messages_sha(work), schema=schema_name,
                    seed=use_seed, temperature=use_temp, raw=reply.text, finish=reply.finish,
                    cached=reply.cached, repair_passes=attempt, error=error,
                    tokens_in=reply.tokens_in, tokens_out=reply.tokens_out,
                    cost_usd=round(reply.cost_usd, 6), latency_ms=reply.latency_ms,
                    raw_sha=sha(reply.text),
                    parsed_sha=fingerprint(parsed) if parsed is not None else None,
                    output_sha=fingerprint(obj.model_dump(mode="json")) if obj else None,
                    trace_id=self.trace_id,
                )

            if obj is not None:
                if attempt:
                    self.stats["repairs"] += attempt
                return Outcome(
                    obj=obj, raw=raw, stage=stage, model=reply.model, tokens_in=reply.tokens_in,
                    tokens_out=reply.tokens_out, cost_usd=reply.cost_usd,
                    latency_ms=reply.latency_ms, repair_passes=attempt, cached=reply.cached,
                    trace_id=self.trace_id or "",
                )

            last_error = error or "unknown error"
            if attempt < repairs_allowed:
                work = work + [{"role": "assistant", "content": raw},
                               {"role": "user", "content": self._repair_prompt(stage, schema_full, last_error)}]

        self.stats["failures"] += 1
        if self.tracer is not None:
            self.tracer.record("model_failure", stage=stage, attempts=attempts,
                               error=last_error, trace_id=self.trace_id)
        raise ModelRepairFailed(stage, attempts, last_error, raw)

    def text_call(self, stage: str, messages: list[dict], **kwargs) -> Outcome:
        """Unstructured stage (e.g. the athlete-facing note) — still traced, cached and metered."""

        class _Text(BaseModel):
            text: str

        out = self.json_call(stage, messages, _Text, **kwargs)
        return out

    # ------------------------------------------------------------------ replay
    def replay(self, events: list[dict]) -> list[dict]:
        """Re-issue recorded calls against the cache only, with no provider contact.

        The claim being tested is byte-level: the same messages must resolve to the same cached
        reply, and that reply must parse to the same object. A miss or a drift is reported as a
        failure rather than silently re-asking the model.
        """
        results = []
        for event in events:
            if event.get("kind") != "model_call":
                continue
            stage = event["stage"]
            key = event.get("cache_key")
            if key is None:
                key = cache_key(stage, event["messages"], event.get("schema", ""),
                                int(event.get("seed", self.seed)),
                                event.get("provider", self.provider.name),
                                float(event.get("temperature", self.temperature)))
            stored = self.db.cache_get(key)
            if stored is None:
                results.append({"stage": stage, "ok": False, "reason": "cache miss",
                                "provider_calls": 0})
                continue
            text = stored.get("text", "")
            raw_sha = sha(text)
            try:
                parsed_sha = fingerprint(parse_json(text))
            except ValueError:
                parsed_sha = None
            checks = {
                "stage": stage,
                "raw_match": raw_sha == event.get("raw_sha"),
                "parsed_match": parsed_sha == event.get("parsed_sha"),
                "cost_usd": stored.get("cost_usd", 0.0),
                "provider_calls": 0,
            }
            checks["ok"] = checks["raw_match"] and (
                event.get("parsed_sha") is None or checks["parsed_match"])
            if not checks["ok"]:
                checks["reason"] = "raw drift" if not checks["raw_match"] else "parsed drift"
            results.append(checks)
        return results


def routing_from_env() -> dict[str, str]:
    """Per-stage model routing: appraisal/selection can use a cheaper model than drafting."""
    out: dict[str, str] = {}
    for pair in filter(None, (p.strip() for p in os.environ.get("COACH_STAGE_ROUTING", "").split(","))):
        if "=" in pair:
            stage, name = pair.split("=", 1)
            out[stage.strip()] = name.strip()
    return out
