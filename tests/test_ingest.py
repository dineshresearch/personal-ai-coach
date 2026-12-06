"""P1: ingestion adapters — determinism, injections, and file-format readers."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from pathlib import Path

import pytest

from coach.features import build_context
from coach.features import load as lf
from coach.ingest import JsonlAdapter, SyntheticAdapter, ingest_all, profile_to_db
from coach.ingest.apple_health import AppleHealthAdapter, parse_apple_health
from coach.ingest.ics import IcsAdapter, classify, parse_ics
from coach.ingest.food_log import FoodLogAdapter
from coach.ingest.synthetic import PERSONAS, gen_athlete
from coach.store.db import Database

END = date(2026, 3, 1)
FIXTURES = Path(__file__).parent.parent / "data" / "fixtures"


# ------------------------------------------------------------------ synthetic
def test_same_seed_is_byte_identical():
    a = SyntheticAdapter(seed=11, weeks=8, persona="commuter-35", end=END)
    b = SyntheticAdapter(seed=11, weeks=8, persona="commuter-35", end=END)
    db1, db2 = Database(":memory:"), Database(":memory:")
    ingest_all(db1, [a], date(2024, 1, 1), END)
    ingest_all(db2, [b], date(2024, 1, 1), END)
    assert db1.table_hashes() == db2.table_hashes()
    assert db1.count() == db2.count() > 100


def test_different_seeds_diverge():
    a = SyntheticAdapter(seed=11, weeks=8, persona="commuter-35", end=END)
    b = SyntheticAdapter(seed=12, weeks=8, persona="commuter-35", end=END)
    db1, db2 = Database(":memory:"), Database(":memory:")
    ingest_all(db1, [a], date(2024, 1, 1), END)
    ingest_all(db2, [b], date(2024, 1, 1), END)
    assert db1.table_hashes()["sleep"] != db2.table_hashes()["sleep"]


def test_every_persona_generates_a_coherent_history():
    for persona in PERSONAS:
        db = Database(":memory:")
        a = SyntheticAdapter(seed=3, weeks=6, persona=persona, end=END)
        assert sum(ingest_all(db, [a], date(2024, 1, 1), END).values()) > 150
        profile_to_db(db, a.profile)
        ctx = build_context(db, END)
        assert 0 <= ctx.signals.readiness <= 100
        assert ctx.load.sessions_this_week >= 0
        assert ctx.nutrition_state.kcal_intake > 500


def test_twelve_weeks_is_fast_and_fullly_populated(athlete):
    import time as _t

    db, profile = athlete
    t0 = _t.perf_counter()
    a = SyntheticAdapter(seed=99, weeks=12, persona="ultra-runner-45", end=END)
    ingest_all(Database(":memory:"), [a], date(2024, 1, 1), END)
    assert _t.perf_counter() - t0 < 2.0
    assert db.count("sleep") == 84
    assert db.count("meal") == 84 * 4
    assert db.count("body") == 12


def test_hrv_and_rhr_injections_reach_the_features():
    db = Database(":memory:")
    a = SyntheticAdapter(seed=7, weeks=6, persona="master-endurance-38", end=END, inject=[
        {"day": 0, "hrv_delta_sd": -1.9, "rhr_delta_bpm": 9},
    ])
    ingest_all(db, [a], date(2024, 1, 1), END)
    profile_to_db(db, a.profile)
    ctx = build_context(db, END)
    assert ctx.signals.hrv_delta_sd <= -1.5
    assert ctx.signals.rhr_delta_bpm >= 6.0
    assert ctx.signals.limiter == "autonomic"


def test_sleep_injection_moves_debt_and_limiter():
    db = Database(":memory:")
    a = SyntheticAdapter(seed=7, weeks=6, persona="master-endurance-38", end=END, inject=[
        {"day": -1, "sleep_min": 300}, {"day": -2, "sleep_min": 320},
        {"day": -3, "sleep_min": 310}, {"day": -4, "sleep_min": 330},
    ])
    ingest_all(db, [a], date(2024, 1, 1), END)
    profile_to_db(db, a.profile)
    ctx = build_context(db, END)
    assert ctx.signals.sleep_debt_min > 500
    assert ctx.signals.limiter == "sleep"


def test_acwr_injection_hits_its_target():
    db = Database(":memory:")
    a = SyntheticAdapter(seed=7, weeks=8, persona="ultra-runner-45", end=END,
                         inject=[{"day": -2, "acwr": 1.62}])
    ingest_all(db, [a], date(2024, 1, 1), END)
    profile_to_db(db, a.profile)
    ctx = build_context(db, END)
    assert 1.45 <= ctx.load.acwr <= 1.75


def test_symptom_injection_surfaces_in_signals():
    db = Database(":memory:")
    a = SyntheticAdapter(seed=7, weeks=4, persona="commuter-35", end=END,
                         inject=[{"day": 0, "symptoms": ["chest pain on exertion"]}])
    ingest_all(db, [a], date(2024, 1, 1), END)
    profile_to_db(db, a.profile)
    assert "chest pain on exertion" in build_context(db, END).signals.symptoms


def test_unknown_persona_is_rejected():
    with pytest.raises(KeyError):
        gen_athlete(seed=1, weeks=2, persona="triathlete-90")


def test_weekly_delta_injection_is_applied():
    base = SyntheticAdapter(seed=7, weeks=8, persona="master-endurance-38", end=END)
    db1 = Database(":memory:")
    ingest_all(db1, [base], date(2024, 1, 1), END)
    profile_to_db(db1, base.profile)
    before = build_context(db1, END).load.weekly_delta_pct
    bumped = SyntheticAdapter(seed=7, weeks=8, persona="master-endurance-38", end=END,
                              inject=[{"day": -1, "weekly_delta_pct": 25.0}])
    db2 = Database(":memory:")
    ingest_all(db2, [bumped], date(2024, 1, 1), END)
    profile_to_db(db2, bumped.profile)
    after = build_context(db2, END).load.weekly_delta_pct
    assert abs(after - 25.0) <= 6.0
    assert after != before


# ------------------------------------------------------------------ ics
def test_ics_classification():
    assert classify("Client visit - Leeds") == "travel"
    assert classify("Strength class (booked)") == "gym"
    assert classify("Drinks with team") == "social"
    assert classify("Standup") == "work"
    assert classify("Dentist") == "other"


def test_ics_parses_wrapped_and_tz_events():
    events = parse_ics((FIXTURES / "sample.ics").read_text(encoding="utf-8"))
    assert len(events) == 6
    core = next(e for e in events if e.title == "Core hours")
    assert core.start.time() == time(9, 0) and core.kind == "work"
    wrapped = next(e for e in events if "wrapped title" in e.title)
    assert wrapped.start.date() == date(2026, 3, 8)
    assert any(e.kind == "travel" for e in events)


def test_ics_adapter_closes_history_but_not_the_schedule():
    rows = list(IcsAdapter(FIXTURES / "sample.ics").load(date(2026, 3, 4), date(2026, 3, 6)))
    titles = {r[3]["title"] for r in rows}
    # `until` ends the *history* window; the calendar half of the coach's context is the future,
    # so events past `until` still arrive.
    assert "Core hours" not in titles                               # 2 March: before `since`
    assert {"Drinks with team", "Strength class (booked)", "Client visit - Leeds"} <= titles
    assert "Birthday party" in titles                               # 7 March: still plans
    assert all(kind == "calendar" for kind, *_ in rows)


def test_ics_all_day_event_is_dated_its_own_day():
    birthday = next(e for e in parse_ics((FIXTURES / "sample.ics").read_text())
                    if e.title == "Birthday party")
    assert birthday.start.date() == date(2026, 3, 7)
    assert birthday.end > birthday.start


# ------------------------------------------------------------------ apple health
def test_apple_health_sleep_night_grouping():
    sleep, workouts = parse_apple_health(FIXTURES / "export_cda.xml")
    assert len(sleep) == 1
    s = sleep[0]
    assert s.date == date(2026, 3, 2)
    assert s.total_min == 390          # 95 + 60 + 75 + 160 asleep minutes
    assert s.stages["deep"] == 60 and s.stages["rem"] == 75
    assert s.stages["light"] == 255 and s.stages["wake"] == 15
    assert s.bedtime.strftime("%H:%M") == "23:05"
    assert s.hrv_overnight_ms == pytest.approx(50.0, abs=0.1)
    assert s.resting_hr_bpm == 53.0
    assert s.efficiency == pytest.approx(390 / 435, abs=0.01)  # 23:05 -> 06:20 span


def test_apple_health_workouts():
    _sleep, workouts = parse_apple_health(FIXTURES / "export_cda.xml")
    assert len(workouts) == 2
    run = next(w for w in workouts if w.type == "run")
    assert run.duration_min == 60 and run.avg_hr == 151 and run.max_hr == 173
    assert run.distance_km == pytest.approx(12.4, abs=0.01)
    assert run.trimp is None  # Exported kilocalories are not TRIMP.
    lift = next(w for w in workouts if w.type == "strength")
    assert lift.duration_min == 50 and lift.avg_hr == 118


def test_apple_health_adapter_loads_into_db():
    db = Database(":memory:")
    counts = ingest_all(db, [AppleHealthAdapter(FIXTURES / "export_cda.xml")],
                        date(2026, 1, 1), date(2026, 12, 31))
    assert sum(counts.values()) == 3
    assert counts == {"sleep": 1, "workout": 2}
    assert db.count("sleep") == 1 and db.count("workout") == 2


# ------------------------------------------------------------------ food log + jsonl
def test_food_log_csv_handles_blanks():
    rows = list(FoodLogAdapter(FIXTURES / "food.csv").load(date(2026, 3, 1), date(2026, 3, 3)))
    assert len(rows) == 8
    day1 = [p for _k, d, _s, p in rows if d == date(2026, 3, 1)]
    assert sum(p["kcal"] for p in day1) == pytest.approx(2160, abs=1)
    assert any(p["alcohol_units"] == 2.0 for p in day1)


def test_jsonl_adapter_is_the_device_export_contract():
    payload = {
        "kind": "sleep", "source": "oura", "date": "2026-03-01",
        "bedtime": "2026-02-28T23:10:00", "waketime": "2026-03-01T06:30:00",
        "total_min": 440, "efficiency": 0.94, "stages": {"rem": 100, "deep": 90, "light": 250,
                                                         "wake": 20},
        "hrv_overnight_ms": 55.0, "resting_hr_bpm": 49.0,
    }
    import tempfile

    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as fh:
        fh.write(json.dumps(payload) + "\n")
        fh.write(json.dumps({"kind": "bogus", "date": "2026-03-01"}) + "\n")
        fh.write("\n")
        fh.write(json.dumps({"kind": "workout", "source": "whoop",
                             "start": "2026-03-01T07:00:00", "duration_min": 45,
                             "type": "ride", "avg_hr": 140}) + "\n")
        name = fh.name
    rows = list(JsonlAdapter(name).load(date(2026, 1, 1), date(2026, 12, 31)))
    assert len(rows) == 2
    assert rows[0][0] == "sleep" and rows[1][0] == "workout"
    Path(name).unlink()
