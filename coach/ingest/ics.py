"""iCalendar (.ics) ingestion — the calendar half of the coach's context."""
from __future__ import annotations

import re
from datetime import date, timedelta, datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path
from typing import Iterator

from ..schema.records import CalendarEvent
from .base import RawRecord, dump

KIND_MAP = {
    "travel": ("flight", "train", "airport", "station", "trip", "commute", "client visit"),
    "gym": ("gym", "class", "session", "pool", "court", "spin", "yoga", "pilates"),
    "family": ("school", "kids", "family", "dinner with", "birthday", "parents"),
    "social": ("drink", "drinks", "pub", "dinner", "party", "wedding", "cinema"),
    "work": ("standup", "meeting", "review", "sync", "1:1", "one:one", "deadline",
             "workshop", "conference", "core hours", "planning", "retro"),
}
LOAD_MAP = {"travel": "high", "work": "medium", "social": "low", "family": "low",
            "gym": "low", "other": "low"}


def classify(title: str) -> str:
    low = title.lower()
    for kind, needles in KIND_MAP.items():
        if any(n in low for n in needles):
            return kind
    return "other"


def _parse_dt(value: str) -> datetime:
    v = value.strip()
    if v.startswith("P"):
        raise ValueError(f"duration values are not supported: {v}")
    if re.fullmatch(r"\d{8}", v):
        return datetime.strptime(v, "%Y%m%d")
    return datetime.fromisoformat(v.replace("Z", "+00:00"))


def parse_ics(text: str) -> list[CalendarEvent]:
    """Unfold wrapped lines, then read each VEVENT."""
    unfolded = re.sub(r"\r?\n[ \t]", "", text)
    events: list[CalendarEvent] = []
    for block in re.findall(r"BEGIN:VEVENT(.*?)END:VEVENT", unfolded, re.S):
        fields, zones = {}, {}
        for line in block.splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            name = key.split(";")[0].upper()
            fields.setdefault(name, val.strip())
            zone = re.search(r";TZID=([^;]+)", key, re.I)
            if zone:
                zones[name] = ZoneInfo(zone.group(1).strip('"'))
        if any(k in fields for k in ("RRULE", "RDATE", "EXDATE", "RECURRENCE-ID")):
            raise ValueError("Expand recurring events in the source calendar before importing")
        if "DTSTART" not in fields or "DTEND" not in fields:
            raise ValueError("Calendar events require both start and end")
        stamps = []
        for name in ("DTSTART", "DTEND"):
            stamp = _parse_dt(fields[name])
            if stamp.tzinfo is None and name in zones:
                zone = zones[name]
                a, b = stamp.replace(tzinfo=zone, fold=0), stamp.replace(tzinfo=zone, fold=1)
                if a.utcoffset() != b.utcoffset():
                    raise ValueError("Ambiguous or nonexistent calendar time; export explicit offsets")
                stamp = a
            stamps.append(stamp)
        start, end = stamps
        if bool(start.tzinfo) != bool(end.tzinfo) or end <= start:
            raise ValueError("Invalid calendar interval")
        title = fields.get("SUMMARY", "event")
        kind = classify(title)
        commute = 60 if kind == "travel" else 0
        events.append(CalendarEvent(
            start=start, end=end, title=title, kind=kind,
            load=LOAD_MAP.get(kind, "low"), commute_min=commute,
        ))
    return sorted(events, key=lambda e: e.start.astimezone(timezone.utc).replace(tzinfo=None) if e.start.tzinfo else e.start)


class IcsAdapter:
    name = "ics"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, since: date, until: date) -> Iterator[RawRecord]:
        horizon = until + timedelta(days=90)
        for e in parse_ics(self.path.read_text(encoding="utf-8", errors="replace")):
            # Future events are the reason this adapter exists: the coach plans into the calendar,
            # so `until` closes the history window and not the schedule horizon.
            if since <= e.start.date() <= horizon:
                yield ("calendar", e.start.date(), self.name, dump(e))
