"""Apple Health (HealthKit) XML export ingestion.

Covers the shapes a coach needs from `export_cda.xml`: nightly SleepAnalysis segments,
HeartRateVariabilitySDNN, resting HeartRate samples and Workout correlations. Anything the
export does not contain (nutrition, calendar) comes from another adapter.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Iterator

from ..schema.records import SleepSession, Workout
from .base import RawRecord, dump

SLEEP_IN_BED = {"HKSleepAnalysisStageInBed", "InBed"}
SLEEP_AWAKE = {"HKSleepAnalysisStageAwake", "Awake"}
SLEEP_REM = {"HKSleepAnalysisStageREM", "REM"}
SLEEP_DEEP = {"HKSleepAnalysisStageDeepUnspecified", "DeepUnspecified", "Deep"}
SLEEP_CORE = {"HKSleepAnalysisStageCore", "Core", "Unspecified"}
SLEEP_ASLEEP = SLEEP_CORE | SLEEP_DEEP | SLEEP_REM | {"HKSleepAnalysisStageAsleep", "Asleep"}
ACTIVITY_MAP = {
    "running": "run", "cycling": "ride", "swimming": "swim", "strengthtraining": "strength",
    "highintensityintervaltraining": "hiit", "walking": "zone2", "yoga": "zone2",
    "elliptical": "zone2", "rowing": "zone2", "basketball": "match", "football": "match",
}


def _attr(node, name: str, default: str = "") -> str:
    """HealthKit exports are inconsistent about attribute capitalisation."""
    for key in (name, name.lower(), name[0].lower() + name[1:], name.upper()):
        val = node.get(key)
        if val is not None:
            return val
    return default


def _dt(value: str) -> datetime:
    return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))


def _night(d: datetime) -> date:
    """A night is labelled by the calendar day you woke up on."""
    if d.hour >= 18:
        return (d + timedelta(days=1)).date()
    return d.date()


def _minutes(items, stages):
    merged = []
    for start, end, value in sorted(items):
        if end <= start:
            raise ValueError("Sleep segments require positive elapsed time")
        if value not in stages:
            continue
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return sum((end - start).total_seconds() / 60 for start, end in merged)


def parse_apple_health(path: str | Path) -> tuple[list[SleepSession], list[Workout]]:
    path = Path(path)
    if path.stat().st_size > 32 * 1024 * 1024:
        raise ValueError("XML exceeds the 32 MiB local import limit")
    content = path.read_bytes()
    if b"\x00" in content or b"<!DOCTYPE" in content.upper() or b"<!ENTITY" in content.upper():
        raise ValueError("XML declarations and entities are not supported")
    segs: dict[date, list[tuple[datetime, datetime, str]]] = defaultdict(list)
    hrv: dict[date, list[float]] = defaultdict(list)
    rhr: dict[date, list[float]] = defaultdict(list)
    workouts: list[Workout] = []

    from io import BytesIO
    for el in ET.iterparse(BytesIO(content), events=("end",)):
        node = el[1]
        tag = node.tag.split(".")[-1]
        if tag == "Record":
            rtype = (_attr(node, "RecordType") or node.get("type", "")).replace("HKCategoryTypeIdentifier", "").replace("HKQuantityTypeIdentifier", "")
            value = _attr(node, "Value")
            value = {"HKCategoryValueSleepAnalysisAsleepCore": "Core", "HKCategoryValueSleepAnalysisAsleepDeep": "Deep", "HKCategoryValueSleepAnalysisAsleepREM": "REM", "HKCategoryValueSleepAnalysisAsleepUnspecified": "Asleep", "HKCategoryValueSleepAnalysisInBed": "InBed", "HKCategoryValueSleepAnalysisAwake": "Awake"}.get(value, value)
            raw_start, raw_end = _attr(node, "StartDate"), _attr(node, "EndDate")
            if not raw_start or not raw_end:
                node.clear(); continue
            start, end = _dt(raw_start), _dt(raw_end)
            if rtype == "SleepAnalysis":
                segs[_night(start)].append((start, end, value))
            elif rtype == "HeartRateVariabilitySDNN":
                hrv[_night(start)].append(float(value))
            elif rtype == "RestingHeartRate" and value:
                rhr[start.date()].append(float(value))
            elif rtype == "HeartRate" and value:
                meta = "".join(e.get("Key", "") + str(e.get("value", e.get("Value", "")))
                               for e in node.iter("MetadataEntry"))
                if "MotionContext" in meta and "1" in meta:
                    rhr[start.date()].append(float(value))
            node.clear()
        elif tag == "Workout" or (tag == "Correlation" and _attr(node, "CorrelationType") == "Workout"):
            w = _workout_from_node(node)
            if w:
                workouts.append(w)
            node.clear()

    sleep = []
    for night in sorted(segs):
        items = sorted(segs[night])
        asleep = _minutes(items, SLEEP_ASLEEP)
        in_bed = _minutes(items, SLEEP_IN_BED)
        span = (max(e for _, e, _ in items) - items[0][0]).total_seconds() / 60
        if asleep <= 0:
            continue
        bed = items[0][0]
        wake = max(e for _, e, _ in items)
        deep = _minutes(items, SLEEP_DEEP)
        rem = _minutes(items, SLEEP_REM)
        awake = _minutes(items, SLEEP_AWAKE)
        if deep + rem > asleep:
            raise ValueError("Conflicting sleep stage samples; select one authoritative device export")
        core = max(0.0, asleep - deep - rem)
        total = int(round(asleep))
        tib = int(round(max(span, in_bed)))
        xs = hrv.get(night) or []
        r = rhr.get(wake.date()) or rhr.get(night) or []
        sleep.append(SleepSession(
            source="apple_health", date=night, bedtime=bed, waketime=wake,
            total_min=total, efficiency=round(total / max(1, tib), 3),
            stages={"wake": int(awake), "rem": int(rem), "light": int(core), "deep": int(deep)},
            hrv_overnight_ms=round(sum(xs) / len(xs), 1) if xs else None,
            resting_hr_bpm=round(sum(r) / len(r), 1) if r else None,
        ))
    return sleep, workouts


def _workout_from_node(node: ET.Element) -> Workout | None:
    activity = node.get("workoutActivityType", "").replace("HKWorkoutActivityType", "").lower()
    for md in node.iter("MetadataEntry"):
        if md.get("Name") in ("HKWorkflowActivityType", "HKActivityType"):
            activity = (_attr(md, "Value") or "").lower().replace(" ", "").replace("-", "")
    def convert(value, unit, factors):
        if unit not in factors:
            raise ValueError("Unsupported or missing workout unit")
        return float(value) * factors[unit]
    minutes = {"s": 1 / 60, "min": 1, "hr": 60}
    kilometres = {"m": .001, "km": 1, "mi": 1.609344}
    duration = convert(node.get("duration"), node.get("durationUnit"), minutes) if node.get("duration") else 0.0
    dist = convert(node.get("totalDistance"), node.get("totalDistanceUnit"), kilometres) if node.get("totalDistance") else 0.0
    for q in node.iter("Quantity"):
        qt = (_attr(q, "QuantityType") or "").lower()
        val = float(_attr(q, "Value") or 0)
        unit = q.get("units", q.get("unit"))
        if "workoutduration" in qt:
            duration = convert(val, unit, minutes)
        elif qt.startswith("distance"):
            dist = convert(val, unit, kilometres)
    if duration <= 0 or not _attr(node, "StartDate"):
        return None
    def hr_of(*names) -> float | None:
        for e in node.iter():
            if e.tag.split(".")[-1] in names and _attr(e, "Value"):
                return float(_attr(e, "Value"))
        return None

    avg = hr_of("AverageHeartRate")
    peak = hr_of("MaximumHeartRate")
    series = [float(_attr(e, "Value")) for e in node.iter()
              if e.tag.split(".")[-1].endswith("HeartRate") and _attr(e, "Value")
              and e.tag.split(".")[-1] not in ("RestingHeartRate",)]
    start = _dt(_attr(node, "StartDate"))
    return Workout(
        source="apple_health", start=start, duration_min=int(round(duration)),
        type=ACTIVITY_MAP.get(activity, "zone2"),
        avg_hr=avg if avg is not None else (
            round(sum(series) / len(series), 1) if series else None),
        max_hr=peak if peak is not None else (max(series) if series else None),
        trimp=None,
        distance_km=round(dist, 2) or None,
    )


class AppleHealthAdapter:
    name = "apple_health"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, since: date, until: date) -> Iterator[RawRecord]:
        sleep, workouts = parse_apple_health(self.path)
        for s in sleep:
            if since <= s.date <= until:
                yield ("sleep", s.date, self.name, dump(s))
        for w in workouts:
            d = w.start.date()
            if since <= d <= until:
                yield ("workout", d, self.name, dump(w))
