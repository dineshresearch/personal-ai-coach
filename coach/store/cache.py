"""Response-cache keys: stable hashing of a stage's prompt so replay is exact."""
from __future__ import annotations

import hashlib
import json
from typing import Any


def cache_key(stage: str, messages: list[dict], schema_name: str, seed: int,
              model: str, temperature: float) -> str:
    h = hashlib.sha256()
    h.update(stage.encode())
    h.update(schema_name.encode())
    h.update(str(seed).encode())
    h.update(model.encode())
    h.update(str(round(temperature, 3)).encode())
    for m in messages:
        h.update(m.get("role", "").encode())
        h.update(json.dumps(m.get("content", ""), sort_keys=True).encode())
    return h.hexdigest()[:32]


def fingerprint(obj: Any) -> str:
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
