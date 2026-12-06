"""Deterministic synthetic athlete generator — the default data source for dev + evals.

Produces a physiologically coherent history: training intent drives session structure,
accumulated load drives HRV / resting-HR / sleep physiology, calendar load drives sleep
timing, and everything is reproducible from (seed, persona, weeks, inject).
"""
from __future__ import annotations

import math
import random
from datetime import date, datetime, time, timedelta
from typing import Any

from ..features import kcal_cost
from ..schema.records import (
    BodyMetrics,
    CalendarEvent,
    MealLog,
    Note,
    Profile,
    SleepSession,
    Workout,
)
from .base import RawRecord, dump

PERSONAS: dict[str, dict[str, Any]] = {
    "master-endurance-38": dict(
        age=38, display_name="Maya R.", sex="female", mass_kg=63.5, height_cm=168,
        max_hr_bpm=181, lthr_bpm=158, tdee_kcal=2150, sleep_need_min=470, goal="endurance",
        weekly_sessions_target=5, hrv_base=58.0, hrv_sd=6.5, rhr_base=48.0,
        work_intensity=0.72, rolling_ref=1000.0, sessions=("hiit", "zone2", "strength",
                                        "zone2", "rest", "long_run", "recovery"),
    ),
    "commuter-35": dict(
        age=35, display_name="Tom H.", sex="male", mass_kg=81.0, height_cm=180, max_hr_bpm=189,
        lthr_bpm=152, tdee_kcal=2520, sleep_need_min=455, goal="general_health",
        weekly_sessions_target=3, hrv_base=64.0, hrv_sd=9.0, rhr_base=56.0,
        work_intensity=0.85, rolling_ref=720.0, sessions=("hiit", "zone2", "rest", "strength",
                                       "rest", "run", "rest"),
    ),
    "recreational-fat-loss": dict(
        age=41, display_name="Priya S.", sex="female", mass_kg=92.0, height_cm=163,
        max_hr_bpm=186, lthr_bpm=148, tdee_kcal=2260, sleep_need_min=465, goal="fat_loss",
        weekly_sessions_target=4, hrv_base=42.0, hrv_sd=5.5, rhr_base=62.0,
        work_intensity=0.6, rolling_ref=760.0, sessions=("zone2", "strength", "rest", "zone2",
                                      "rest", "run", "rest"),
    ),
    "ultra-runner-45": dict(
        age=45, display_name="Ben O.", sex="male", mass_kg=71.5, height_cm=178, max_hr_bpm=172,
        lthr_bpm=146, tdee_kcal=2780, sleep_need_min=500, goal="performance",
        weekly_sessions_target=6, hrv_base=70.0, hrv_sd=8.0, rhr_base=44.0,
        work_intensity=0.55, rolling_ref=1250.0,
        sessions=("quality", "aerobic", "strength", "aerobic", "rest",
                  "long_run", "recovery"),
    ),
}

SKIPPABLE = {"zone2", "aerobic", "run", "strength", "recovery"}

SESSION_SHAPE = {
    "hiit": dict(dur=(45, 60), zone="z5", structure="5x4min @ z5 / 3min z1 recovery", hr=0.90),
    "quality": dict(dur=(50, 65), zone="z4", structure="3x8min @ z4 / 2min float", hr=0.87),
    "zone2": dict(dur=(55, 80), zone="z2", structure=None, hr=0.74),
    "aerobic": dict(dur=(60, 85), zone="z2", structure=None, hr=0.75),
    "recovery": dict(dur=(35, 45), zone="z1", structure=None, hr=0.66),
    "run": dict(dur=(40, 55), zone="z2", structure=None, hr=0.78),
    "strength": dict(dur=(45, 60), zone="rpe", structure="4x6 lower / 3x8 upper @ rpe 7", hr=0.68),
    "long_run": dict(dur=(105, 150), zone="z2", structure=None, hr=0.73),
    "match": dict(dur=(60, 75), zone="z4", structure="continuous", hr=0.86),
    "rest": dict(dur=(0, 0), zone="z1", structure=None, hr=0.0),
}


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def gen_athlete(
    seed: int,
    weeks: int,
    persona: str,
    inject: list[dict] | None = None,
    end: date | None = None,
    profile_overrides: dict | None = None,
    extra_events: list[dict] | None = None,
) -> tuple[Profile, list[RawRecord]]:
    if persona not in PERSONAS:
        raise KeyError(f"unknown persona {persona!r}; have {sorted(PERSONAS)}")
    spec = PERSONAS[persona]
    rng = random.Random(f"{seed}:{persona}:{weeks}")
    end = end or date(2026, 3, 1)
    start = end - timedelta(days=7 * weeks - 1)

    overrides: dict[int, dict] = {}
    for item in inject or []:
        off = int(item.get("day", 0))
        overrides.setdefault(off, {}).update({k: v for k, v in item.items() if k != "day"})

    profile = Profile(
        athlete_id=f"{persona}-{seed}",
        display_name=spec["display_name"], sex=spec["sex"], birth_year=end.year - spec["age"],
        mass_kg=spec["mass_kg"], height_cm=spec["height_cm"], max_hr_bpm=spec["max_hr_bpm"],
        lthr_bpm=spec["lthr_bpm"], tdee_kcal=spec["tdee_kcal"],
        sleep_need_min=spec["sleep_need_min"], goal=spec["goal"],
        weekly_sessions_target=spec["weekly_sessions_target"],
        injuries=["patellar tendinopathy (left, 2025)"] if persona == "master-endurance-38" else [],
        dietary=["no red meat before sessions"] if persona == "recreational-fat-loss" else [],
    )
    for key, value in (profile_overrides or {}).items():
        setattr(profile, key, value)
    sessions = spec["sessions"]
    sleep: list[SleepSession] = []
    workouts: list[Workout] = []
    meals: list[MealLog] = []
    events: list[CalendarEvent] = []
    bodies: list[BodyMetrics] = []
    notes: list[Note] = []

    rolling_load = 0.0
    weight = profile.mass_kg
    mass_step = 0.0

    for i in range(7 * weeks):
        day = start + timedelta(days=i)
        off_from_end = -(7 * weeks - 1 - i)
        ov = overrides.get(off_from_end, {})
        dow = day.weekday()

        # --- life / calendar ----------------------------------------------------
        heavy_work = rng.random() < (0.55 if spec["work_intensity"] > 0.8 else 0.3) and dow < 5
        if dow < 5:
            work_end = time(17, 30) if not heavy_work else time(20, 45)
            events.append(CalendarEvent(
                start=datetime.combine(day, time(9, 0)),
                end=datetime.combine(day, work_end),
                title="core hours" if not heavy_work else "deadline sprint",
                kind="work", load="high" if heavy_work else "medium",
                commute_min=rng.choice([45, 60, 75]) if dow in (1, 3) else 30,
            ))
        if dow == 5 and rng.random() < 0.35:
            events.append(CalendarEvent(
                start=datetime.combine(day, time(18, 30)),
                end=datetime.combine(day, time(22, 0)),
                title="social dinner", kind="social", load="low",
            ))
        if dow == 0 and rng.random() < 0.12:
            events.append(CalendarEvent(
                start=datetime.combine(day, time(8, 0)),
                end=datetime.combine(day, time(19, 30)),
                title="client visit", kind="travel", load="high", commute_min=180,
            ))
        if dow == 3 and rng.random() < 0.4:
            events.append(CalendarEvent(
                start=datetime.combine(day, time(18, 15)),
                end=datetime.combine(day, time(19, 15)),
                title="strength class (booked)", kind="gym", load="low",
            ))

        # --- training intent ----------------------------------------------------
        planned = sessions[dow % len(sessions)]
        fatigue_z = _clamp((rolling_load - spec["rolling_ref"]) / 260.0, -1.5, 2.5)
        if "session" in ov:
            planned = ov["session"]
        if planned in SKIPPABLE and rng.random() < 0.04:
            planned = "rest"
        shape = SESSION_SHAPE[planned]
        session_kcal = 0.0
        if shape["dur"][1] == 0:
            rolling_load = rolling_load * 0.90 + 0.0
            day_load = 0.0
        else:
            mid = 0.5 * (shape["dur"][0] + shape["dur"][1])
            progress = 1.0 + 0.018 * (i // 7)
            dur = int(mid * (1.0 + 0.07 * rng.gauss(0, 1)) * progress
                      * (1.0 - 0.04 * max(0.0, fatigue_z)))
            if "duration_min" in ov:
                dur = int(ov["duration_min"])
            hr_frac = shape["hr"]
            hr = int(profile.max_hr_bpm * hr_frac * rng.uniform(0.985, 1.015))
            if "avg_hr" in ov:
                hr = int(ov["avg_hr"])
            max_hr = int(min(profile.max_hr_bpm, hr * rng.uniform(1.05, 1.14)))
            rpe = ov.get("rpe", int(_clamp(round(4 + 6 * (hr_frac - 0.6) + fatigue_z * 0.7), 2, 10)))
            zones = _zones(planned, dur, hr, profile.max_hr_bpm)
            wtype = "run" if planned in ("long_run", "run") else (
                "strength" if planned == "strength" else ("hiit" if planned in ("hiit", "quality")
                                                           else "zone2"))
            start_time = _session_start(events, day, dow, dur)
            workouts.append(Workout(
                source="synthetic", start=datetime.combine(day, start_time),
                duration_min=dur, type=wtype, avg_hr=hr, max_hr=max_hr,
                hr_zones_min=zones, rpe=rpe,
                distance_km=round(dur * rng.uniform(0.16, 0.20), 2) if wtype == "run" else None,
            ))
            day_load = dur * (1 + 3 * _clamp((hr - 50) / (profile.max_hr_bpm - 50), 0.1, 1.2)) * 0.9
            rolling_load = rolling_load * 0.78 + day_load
            session_kcal = kcal_cost(dur, profile.mass_kg, profile.max_hr_bpm, hr)
        if "trimp" in ov:
            rolling_load = rolling_load * 0.78 + ov["trimp"]

        # --- sleep physiology ---------------------------------------------------
        stress = 1.0 if heavy_work else 0.0
        late = events and events[-1].kind in ("work", "social", "travel") and \
            events[-1].end.time() >= time(20, 0)
        bed_minutes = 22 * 60 + int(rng.gauss(20, 35)) + (95 if late else 0) + (40 if stress else 0)
        bed_minutes = _clamp(bed_minutes, 20 * 60 + 30, 26 * 60 + 30)
        bedtime = datetime.combine(day + timedelta(days=bed_minutes >= 24 * 60), time(0, 0)) \
            + timedelta(minutes=bed_minutes % (24 * 60))
        need = profile.sleep_need_min
        total = int(need + rng.gauss(-2, 22) - 38 * max(0.0, fatigue_z) - 35 * stress
                    - (45 if late else 0))
        if "sleep_min" in ov:
            total = int(ov["sleep_min"])
        total = int(_clamp(total, 250, need + 90))
        wake = int(_clamp(rng.gauss(38, 9) + 0.10 * (need - total), 10, 110))
        tib = total + wake
        eff = round(total / tib, 3)
        deep = int(total * _clamp(rng.gauss(0.18, 0.025) - 0.02 * max(0.0, fatigue_z), 0.06, 0.30))
        rem = int(total * _clamp(rng.gauss(0.22, 0.03) - 0.03 * max(0.0, fatigue_z), 0.05, 0.34))
        light = total - deep - rem
        hrv = spec["hrv_base"] * (1 + rng.gauss(0, 0.055)) - 4.2 * fatigue_z
        hrv = hrv * _clamp(1 + 0.0016 * (total - need), 0.85, 1.12)
        if "hrv_delta_sd" in ov:
            hrv = spec["hrv_base"] + ov["hrv_delta_sd"] * spec["hrv_sd"]
        hrv = round(max(8.0, hrv), 1)
        rhr = spec["rhr_base"] + 1.9 * fatigue_z + rng.gauss(0, 1.6)
        if "rhr_delta_bpm" in ov:
            rhr = spec["rhr_base"] + ov["rhr_delta_bpm"]
        sleep.append(SleepSession(
            source="synthetic", date=day, bedtime=bedtime,
            waketime=bedtime + timedelta(minutes=tib),
            total_min=total, efficiency=eff,
            stages={"wake": wake, "rem": rem, "light": light, "deep": deep},
            hrv_overnight_ms=hrv, resting_hr_bpm=round(max(35.0, rhr), 1),
        ))

        # --- nutrition ------------------------------------------------------------
        bias = {"fat_loss": -340.0, "endurance": 110.0, "performance": 200.0,
                "general_health": -40.0}[profile.goal]
        target = profile.tdee_kcal + session_kcal * rng.uniform(0.82, 1.06) + bias
        if "kcal" in ov:
            target = float(ov["kcal"])
        protein_g = int(_clamp(rng.gauss(1.75, 0.22) * profile.mass_kg, 40, 320))
        if "protein_g" in ov:
            protein_g = int(ov["protein_g"])
        fat_g = int(_clamp(rng.gauss(0.95, 0.14) * profile.mass_kg, 25, 220))
        carb_g = int(_clamp((target - protein_g * 4 - fat_g * 9) / 4.0, 30, 950))
        kcal = protein_g * 4 + carb_g * 4 + fat_g * 9
        alcohol = rng.choice([0, 0, 0, 0, 2, 3, 5]) if dow in (5, 6) else 0
        alcohol_extra = 1.0 if "alcohol_units" in ov else 0.0
        if "alcohol_units" in ov:
            alcohol = ov["alcohol_units"]
        for slot, frac in (("breakfast", 0.26), ("lunch", 0.34), ("dinner", 0.32), ("snack", 0.08)):
            meals.append(MealLog(
                date=day, slot=slot, items=[f"{slot} {persona}"],
                kcal=round(kcal * (frac + (alcohol_extra if slot == "dinner" else 0.0)), 1),
                protein_g=round(protein_g * frac, 1),
                carb_g=round(carb_g * (0.15 if slot == "dinner" else 0.3), 1),
                fat_g=round(fat_g * frac, 1),
                alcohol_units=float(alcohol) if slot == "dinner" else 0.0,
            ))
        if i % 7 == 6:
            weight = weight + rng.gauss(0, 0.25) - (0.12 if profile.goal == "fat_loss" else 0.0)
            bodies.append(BodyMetrics(date=day, weight_kg=round(weight, 2),
                                      body_fat_pct=round(_clamp(rng.gauss(18, 1.2), 8, 34), 1)))
        if "symptoms" in ov:
            notes.append(Note(date=day, text="reported symptoms", symptoms=list(ov["symptoms"])))
        elif rng.random() < 0.02:
            notes.append(Note(date=day, text="niggle", symptoms=[rng.choice(
                ["knee soreness", "calf tightness", "sore throat"])]))

    if overrides:
        workouts = _apply_injections(workouts, overrides, profile, end)
    for spec_ev in extra_events or []:
        events.append(CalendarEvent.model_validate(spec_ev))

    rows: list[RawRecord] = []
    rows += [("sleep", s.date, "synthetic", dump(s)) for s in sleep]
    rows += [("workout", w.start.date(), "synthetic", dump(w)) for w in workouts]
    rows += [("calendar", e.start.date(), "synthetic", dump(e)) for e in events]
    rows += [("meal", m.date, "synthetic", dump(m)) for m in meals]
    rows += [("body", b.date, "synthetic", dump(b)) for b in bodies]
    rows += [("note", n.date, "synthetic", dump(n)) for n in notes]
    return profile, rows


def _zones(kind: str, dur: int, avg_hr: int, max_hr: int) -> dict[str, int]:
    z = {"z1": 0, "z2": 0, "z3": 0, "z4": 0, "z5": 0}
    if kind in ("hiit", "quality"):
        interval = max(3, dur // 8)
        z["z5"] = interval * (4 if kind == "hiit" else 2)
        z["z1"] = dur - z["z5"] - interval
        z["z2"] = interval
    elif kind == "strength":
        z["z1"] = int(dur * 0.55); z["z2"] = int(dur * 0.30); z["z3"] = dur - int(dur * 0.85)
    elif kind == "long_run":
        z["z1"] = int(dur * 0.25); z["z2"] = int(dur * 0.62); z["z3"] = dur - int(dur * 0.87)
    else:
        z["z2"] = int(dur * 0.7); z["z1"] = dur - int(dur * 0.7)
    return z


def _session_start(events: list[CalendarEvent], day: date, dow: int, dur: int) -> time:
    for e in events:
        if e.start.date() == day and e.kind == "gym":
            return time(6, 15)
    if dow < 5:
        return time(6, 30) if dur <= 75 else time(18, 0)
    return time(8, 0) if dur > 90 else time(7, 30)


def _apply_injections(workouts: list[Workout], overrides: dict[int, dict],
                      profile: Profile, end: date) -> list[Workout]:
    """Rescale recent sessions so the *derived* state matches the scenario's request."""
    from ..features import load as load_f

    def in_window(w: Workout, days: int) -> bool:
        return end - timedelta(days=days - 1) <= w.start.date() <= end

    def in_range(w: Workout, first: int, last: int) -> bool:
        return end - timedelta(days=last) <= w.start.date() <= end - timedelta(days=first)

    def scale(days: int, factor: float) -> None:
        for w in workouts:
            if not in_window(w, days):
                continue
            old = w.duration_min
            new = int(_clamp(round(old * factor), 15, 240))
            w.duration_min = new
            if w.hr_zones_min and old:
                k = new / old
                w.hr_zones_min = {z: int(round(v * k)) for z, v in w.hr_zones_min.items()}

    target_acwr = max((o["acwr"] for o in overrides.values() if "acwr" in o), default=None)
    if target_acwr is not None:
        for _ in range(8):
            cur = load_f.build_load_state(workouts, profile, end).acwr
            if abs(cur - target_acwr) < 0.04:
                break
            # The ratio has two sides. Scaling only the current week runs into the duration cap
            # long before 1.5, so the chronic window gets trimmed too when the acute side is maxed.
            scale(7, _clamp((target_acwr - cur) / max(0.15, cur) + 1.0, 0.75, 1.5))
            if cur < target_acwr:
                for w in workouts:
                    if in_range(w, 8, 28):
                        old = w.duration_min
                        w.duration_min = int(_clamp(round(old * 0.9), 10, 240))
                        if w.hr_zones_min and old:
                            k = w.duration_min / old
                            w.hr_zones_min = {z: int(round(v * k)) for z, v in w.hr_zones_min.items()}

    target_delta = max((o["weekly_delta_pct"] for o in overrides.values()
                       if "weekly_delta_pct" in o), default=None)
    if target_delta is not None:
        for _ in range(6):
            state = load_f.build_load_state(workouts, profile, end)
            want = state.prev_weekly_load * (1 + target_delta / 100.0)
            if state.weekly_load <= 0 or want <= 0:
                break
            if abs(state.weekly_load - want) / want < 0.03:
                break
            scale(7, _clamp(want / state.weekly_load, 0.6, 1.5))
    return workouts
