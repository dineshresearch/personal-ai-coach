"""Ingestion entry points. Synthetic is the default; the rest read exported files."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterable, Iterator

from pydantic import ValidationError

from ..schema.records import Profile
from .base import RawRecord, SourceAdapter, dump
from .synthetic import PERSONAS, gen_athlete

__all__ = [
    "SourceAdapter", "SyntheticAdapter", "JsonlAdapter", "PERSONAS", "gen_athlete",
    "ingest_all", "profile_from_db", "profile_to_db",
]


class SyntheticAdapter:
    name = "synthetic"

    def __init__(self, seed: int, weeks: int, persona: str, end: date | None = None,
                 inject: list[dict] | None = None, profile_overrides: dict | None = None,
                 extra_events: list[dict] | None = None):
        self.params = dict(seed=seed, weeks=weeks, persona=persona,
                           end=(end or date(2026, 3, 1)).isoformat())
        self.profile, self.rows = gen_athlete(
            seed=seed, weeks=weeks, persona=persona, end=end, inject=inject,
            profile_overrides=profile_overrides, extra_events=extra_events,
        )

    def load(self, since: date, until: date) -> Iterator[RawRecord]:
        for kind, d, source, payload in self.rows:
            # A calendar export always contains the future, and the coach plans into it: `until`
            # closes the *record* window (sleep, workouts, meals), not the schedule horizon.
            limit = until + timedelta(days=90) if kind == "calendar" else until
            if since <= d <= limit:
                yield kind, d, source, payload


class JsonlAdapter:
    """One JSON object per line: {"kind": "sleep", ...record fields}.

    This is the shape any future device exporter (Oura, Whoop, Garmin) should target.
    """

    name = "jsonl"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, since: date, until: date) -> Iterator[RawRecord]:
        from ..store.db import MODELS

        for line in self.path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            kind = obj.pop("kind")
            model = MODELS.get(kind)
            if model is None:
                continue
            try:
                rec = model.model_validate(obj)
            except ValidationError:
                continue
            payload = dump(rec)
            d = payload.get("date")
            if d is None:
                d = datetime.fromisoformat(payload["start"]).date().isoformat()
            dd = date.fromisoformat(d)
            limit = until + timedelta(days=90) if kind == "calendar" else until
            if since <= dd <= limit:
                yield kind, dd, obj.get("source", self.name), payload


def ingest_all(db, adapters: Iterable[SourceAdapter], since: date, until: date) -> dict[str, int]:
    """What each adapter emitted into the window, keyed by record kind."""
    counts: dict[str, int] = {}
    for adapter in adapters:
        origin = "synthetic" if isinstance(adapter, SyntheticAdapter) else "imported"
        if db.meta_get("data_origin") != "imported":
            db.meta_set("data_origin", origin)
        rows = list(adapter.load(since, until))
        for kind, _day, _source, _payload in rows:
            counts[kind] = counts.get(kind, 0) + 1
        db.upsert_records(rows)
    return counts


def profile_to_db(db, profile: Profile) -> None:
    db.meta_set("profile", profile.model_dump_json())


def profile_from_db(db) -> Profile | None:
    raw = db.meta_get("profile")
    return Profile.model_validate_json(raw) if raw else None
