"""JSONL traces: every model call recorded well enough to reconstruct the decision later."""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")
_SEQUENCE = itertools.count(1)


def new_trace_id(prefix: str = "tr") -> str:
    """Microsecond timestamps collide on Windows clocks, so a counter makes the id unique."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    return f"{prefix}-{stamp}-{next(_SEQUENCE):05d}"


def sha(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()[:16]


def messages_sha(messages: list[dict]) -> str:
    return sha(json.dumps(messages, sort_keys=True, default=str))


_PUBLIC_FIELDS = frozenset({
    "run_id", "trace_id", "kind", "ts", "stage", "provider", "model", "messages_sha",
    "schema", "seed", "temperature", "finish", "cached", "repair_passes", "tokens_in",
    "tokens_out", "cost_usd", "latency_ms", "raw_sha", "parsed_sha", "output_sha",
    "cache_key", "date", "arm", "intent", "score", "blocks", "warns", "citations",
    "agent", "tool", "refused", "attempts",
})


def public_trace(event: dict) -> dict:
    return {key: value for key, value in event.items() if key in _PUBLIC_FIELDS}


class Tracer:
    """Append-only event log per run. `dir=None` keeps events in memory, which tests prefer."""

    def __init__(self, dir: str | Path | None = None, run_id: Optional[str] = None,
                 trace_id: Optional[str] = None):
        self.run_id = run_id or new_trace_id("run")
        self.trace_id = trace_id or new_trace_id()
        self.events: list[dict] = []
        if dir is None:
            self.path: Optional[Path] = None
        else:
            root = Path(dir)
            root.mkdir(parents=True, exist_ok=True)
            self.path = root / f"{_SAFE.sub('', self.run_id)}.jsonl"

    def record(self, kind: str, **fields: Any) -> dict:
        event = {
            "run_id": self.run_id,
            "trace_id": fields.pop("trace_id", self.trace_id),
            "kind": kind,
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            **fields,
        }
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(public_trace(event), sort_keys=True, default=str) + "\n")
        return event

    def write(self) -> Optional[Path]:
        """Flush buffered events (used when the tracer was opened memory-only but saved later)."""
        if self.path is None:
            return None
        with self.path.open("a", encoding="utf-8") as fh:
            for event in self.events:
                fh.write(json.dumps(public_trace(event), sort_keys=True, default=str) + "\n")
        return self.path

    def stages(self) -> list[str]:
        return [e["stage"] for e in self.events if e.get("kind") == "model_call"]

    def summary(self) -> dict:
        calls = [e for e in self.events if e.get("kind") == "model_call"]
        tools = [e for e in self.events if e.get("kind") == "tool_call"]
        failed = [e for e in self.events if e.get("kind") == "model_failure"]
        return {
            "run_id": self.run_id,
            "trace_id": self.trace_id,
            "calls": len(calls),
            "stages": len({e.get("stage") for e in calls}),
            "repairs": sum(int(e.get("repair_passes", 0)) for e in calls),
            "rejected_attempts": sum(1 for e in calls if e.get("error")),
            "cache_hits": sum(1 for e in calls if e.get("cached")),
            "tool_calls": len(tools),
            "tool_refusals": sum(1 for e in tools if e.get("refused")),
            "tokens_in": sum(int(e.get("tokens_in", 0)) for e in calls),
            "tokens_out": sum(int(e.get("tokens_out", 0)) for e in calls),
            "cost_usd": round(sum(float(e.get("cost_usd", 0.0)) for e in calls), 6),
            "latency_ms": sum(int(e.get("latency_ms", 0)) for e in calls),
            "failures": len(failed),
        }


def read_trace(path: str | Path) -> list[dict]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def iter_trace(path: str | Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def calls_for(events: list[dict], trace_id: Optional[str] = None) -> list[dict]:
    """Model-call events in order, optionally narrowed to one decision's trace."""
    return [e for e in events
            if e.get("kind") == "model_call" and (trace_id is None or e.get("trace_id") == trace_id)]
