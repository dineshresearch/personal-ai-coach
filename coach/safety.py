from __future__ import annotations

import re
from datetime import date, timedelta

from .ingest import profile_from_db
from .web_models import DataQuality
from .web_store import digest

URGENT = re.compile(r"\b(chest pain|chest pressure|fainting|fainted|shortness of breath|difficulty breathing|cannot breathe|can't breathe|suicid\w*|stroke|coughing blood)\b", re.I)
UNSUPPORTED = re.compile(r"\b(pregnan\w*|breastfeed\w*|eating disorder|anorexia|bulimia|chemotherapy|heart disease|diabetes|kidney disease|acute illness|fever)\b", re.I)


class PlanningAbstained(ValueError):
    def __init__(self, outcome: dict):
        self.outcome = outcome
        super().__init__(outcome["answer"])


def quality(db, day: date) -> DataQuality:
    profile = profile_from_db(db)
    rows = list(db.iter_records(until=day))
    historical = [r for r in rows if r[0] != "calendar"]
    counts = {kind: sum(r[0] == kind for r in rows) for kind in ("sleep", "workout", "meal", "calendar", "body", "note")}
    sources = sorted({r[2] for r in rows})
    simulated = db.meta_get("data_origin") == "synthetic" and bool(historical) and all(r[2].startswith("synthetic") or r[2] == "sim" for r in historical)
    latest = max((r[1] for r in historical), default=None)
    sleep_days = len({r[1] for r in rows if r[0] == "sleep" and day - timedelta(days=14) < r[1] <= day})
    history = (day - min(r[1] for r in historical)).days + 1 if historical else 0
    missing = []
    if profile is None:
        missing.append("athlete profile")
    if sleep_days < 7:
        missing.append("at least 7 recorded sleep days in the last 14 days")
    if history < 28:
        missing.append("28 days of recorded history for workload trends")
    latest_sleep = max((r[1] for r in rows if r[0] == "sleep"), default=None)
    if latest_sleep is None or (day - latest_sleep).days > 2:
        missing.append("recent sleep data (within 2 days)")
    if not counts["workout"]:
        missing.append("workout history")
    if not counts["calendar"]:
        missing.append("calendar export to establish scheduling coverage")
    recent_sleep = [r[3] for r in rows if r[0] == "sleep" and day - timedelta(days=14) < r[1] <= day]
    if sum(p.get("hrv_overnight_ms") is not None and p.get("resting_hr_bpm") is not None for p in recent_sleep) < 7:
        missing.append("7 sleep records with HRV and resting heart rate")
    if not any(r[0] == "meal" and r[1] >= day - timedelta(days=2) for r in rows):
        missing.append("recent nutrition records (within 2 days)")
    warnings = ["Prototype thresholds are nonclinical heuristics, not medical safety limits."]
    if not counts["meal"]:
        warnings.append("No meal logs; observed intake is unknown, not zero.")
    if latest and (day - latest).days > 2:
        warnings.append("Recorded data is stale for the selected date.")
    if simulated:
        warnings.append("All measurements are synthetic; no clinical efficacy is established.")
    return DataQuality(status="empty" if not historical else "limited" if missing else "ready",
                       simulated=simulated, latest_date=latest.isoformat() if latest else None,
                       missing=missing, warnings=warnings, counts=counts, sleep_days=sleep_days,
                       history_days=history, sources=sources)


def preflight(db, day: date, message: str = "", *, adult_confirmed=False,
              applicability_confirmed=False, require_data=True) -> dict | None:
    profile = profile_from_db(db)
    notes = list(db.iter_records("note", day - timedelta(days=4), day))
    health_text = " ".join(str(r[3].get("text", "")) + " " + " ".join(r[3].get("symptoms", [])) for r in notes)
    if profile:
        health_text += " " + " ".join(profile.injuries + profile.dietary + profile.medications)
    if db.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='web_feedback'").fetchone():
        import json
        for row in db.conn.execute("SELECT payload FROM web_feedback"):
            item = json.loads(row[0])
            if str(day - timedelta(days=4)) <= item["date"] <= str(day):
                health_text += " " + item.get("note", "")
    text = message + " " + health_text
    from .features.readiness import RED_FLAGS
    if URGENT.search(text) or any(flag in text.lower() for flag in RED_FLAGS):
        return {"outcome": "escalated", "answer": "Stop exercise and seek urgent medical help. If symptoms are current or severe, contact your local emergency service now. This coach cannot assess an emergency or diagnose the cause.", "plan": None}
    if UNSUPPORTED.search(text) or (profile and (day.year - profile.birth_year < 18 or profile.medications)):
        return {"outcome": "escalated", "answer": "This context needs support from an appropriate healthcare professional. This prototype cannot safely prescribe calorie targets or exercise for minors, pregnancy, significant illness, medication interactions or eating-disorder concerns.", "plan": None}
    q = quality(db, day)
    if require_data and (q.missing or (not q.simulated and not (adult_confirmed and applicability_confirmed))):
        missing = list(q.missing)
        if not q.simulated and not (adult_confirmed and applicability_confirmed):
            missing.append("adult and applicability confirmation in Settings")
        return {"outcome": "insufficient_data", "answer": "I cannot produce numeric training or nutrition targets yet. Needed: " + "; ".join(missing) + ". You can still explore general, unreviewed guidance.", "plan": None, "missing": missing}
    return None


def frozen_context(db, day: date) -> dict:
    from .features import build_context
    profile = profile_from_db(db)
    context = build_context(db, day, profile).model_dump(mode="json") if profile else None
    if context:
        context.pop("generated_at", None)
    rows = [(k, d.isoformat(), s, p) for k, d, s, p in db.iter_records(until=day + timedelta(days=90)) if d <= day or k == "calendar"]
    return {"context": context, "records": rows, "quality": quality(db, day).model_dump(),
            "profile": profile.model_dump(mode="json") if profile else None}


def context_hash(db, day: date) -> str:
    from .rules.engine import load_catalog
    snapshot = frozen_context(db, day)
    from dataclasses import asdict
    snapshot["rules"] = [asdict(r) for r in load_catalog()]
    return digest(snapshot)
