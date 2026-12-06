"""Source adapter contract: every ingestion path yields (kind, date, source, payload)."""
from __future__ import annotations

from datetime import date, datetime
from typing import Iterable, Iterator, Protocol, runtime_checkable

from pydantic import BaseModel

RawRecord = tuple[str, date, str, dict]


@runtime_checkable
class SourceAdapter(Protocol):
    """Anything that can turn an external feed into canonical records."""

    name: str

    def load(self, since: date, until: date) -> Iterator[RawRecord]:  # pragma: no cover
        ...


def dump(model: BaseModel) -> dict:
    return model.model_dump(mode="json")


def rows_from_models(items: Iterable[BaseModel], kind: str, source: str) -> list[RawRecord]:
    out: list[RawRecord] = []
    for m in items:
        payload = dump(m)
        d = payload.get("date")
        if d is None and "start" in payload:
            d = datetime.fromisoformat(payload["start"]).date()
        out.append((kind, date.fromisoformat(d) if isinstance(d, str) else d, source, payload))
    return out
