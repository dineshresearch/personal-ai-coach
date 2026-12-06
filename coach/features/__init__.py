"""Assemble a DayContext from stored records: the single entry point for perception."""
from __future__ import annotations

from datetime import date, datetime, timedelta

from ..schema.context import DayContext, LoadState, NutritionState, Signals
from ..schema.records import CalendarEvent, MealLog, Note, Profile, SleepSession, Workout
from ..store.db import Database
from . import calendar_load as cal
from . import load as load_f
from . import readiness as rd
from . import sleep as sleep_f


REST_KCAL_PER_KG_MIN = 0.015  # ~1 MET above rest
# A zone-4 hour is roughly 9 METs above rest, so the activity multiplier reaches ~8-9x at the
# top of the scale; a 1+3x curve under-reported session burn by 2-3x and let the kcal floor sit
# too low.
ACTIVITY_MULTIPLIER = 9.0

# How far ahead the calendar is scanned for a race. A twelve-week build needs the race date on the
# horizon from week one, so this is deliberately much wider than the day-planning horizon.
RACE_LOOKAHEAD_DAYS = 90


def kcal_cost(duration_min: float, mass_kg: float, max_hr_bpm: float | None,
              avg_hr: float | None) -> float:
    """Above-rest energy cost of a session from duration, mass and heart rate."""
    if duration_min <= 0:
        return 0.0
    ratio = 0.5
    if avg_hr and max_hr_bpm:
        ratio = max(0.15, min(1.2, (avg_hr - 50) / max(1.0, max_hr_bpm - 50)))
    return round(duration_min * mass_kg * REST_KCAL_PER_KG_MIN
                 * (1 + ACTIVITY_MULTIPLIER * ratio), 1)


def exercise_kcal(w: Workout, profile: Profile) -> float:
    """Above-at-rest energy cost of a session; profile.tdee_kcal excludes training."""
    return kcal_cost(w.duration_min, profile.mass_kg, profile.max_hr_bpm, w.avg_hr)


def build_signals(sleep: list[SleepSession], notes: list[Note], l: LoadState,
                  window: cal.CalendarWindow, n: NutritionState,
                  profile: Profile, as_of: date) -> Signals:
    last = sleep_f.last_session(sleep, as_of)
    hrv_latest, hrv_base, hrv_sd = sleep_f.hrv_stats(sleep, as_of)
    rhr_latest, rhr_base, rhr_delta = sleep_f.rhr_stats(sleep, as_of)
    debt = sleep_f.sleep_debt_min(sleep, profile.sleep_need_min, 7, as_of)
    stages = sleep_f.stage_pct(last)
    symptoms = sorted({s for note in notes
                       if as_of - timedelta(days=4) < note.date <= as_of for s in note.symptoms})
    p = rd.penalties(
        hrv_delta_sd=hrv_sd, rhr_delta_bpm=rhr_delta, sleep_debt_min=debt,
        sleep_min_last=(last.total_min if last else profile.sleep_need_min),
        sleep_need_min=profile.sleep_need_min, acwr=l.acwr, monotony=l.monotony,
        weekly_delta_pct=l.weekly_delta_pct, meeting_min=window.meeting_min,
        travel=window.travel, late_finish=window.late_finish is not None,
        balance_kcal=n.balance_kcal, protein_per_kg=n.protein_per_kg,
        alcohol_units=n.alcohol_units, symptoms=symptoms,
    )
    limiter, reason = rd.limiter_for(p)
    return Signals(
        date=as_of,
        hrv_ms=hrv_latest, hrv_baseline_ms=hrv_base, hrv_delta_sd=hrv_sd,
        resting_hr=rhr_latest, resting_hr_baseline=rhr_base, rhr_delta_bpm=rhr_delta,
        sleep_min_last=(last.total_min if last else 0),
        sleep_need_min=profile.sleep_need_min,
        sleep_debt_min=debt,
        sleep_efficiency=(last.efficiency if last else 0.0),
        sleep_consistency=sleep_f.sleep_consistency(sleep, 7),
        rem_pct=stages.get("rem", 0.0),
        readiness=rd.readiness_score(p),
        limiter=limiter, limiter_reason=reason,
        symptoms=symptoms,
    )


def build_nutrition(meals: list[MealLog], workouts: list[Workout], bodies: list,
                    profile: Profile, as_of: date) -> NutritionState:
    day = [m for m in meals if m.date == as_of]
    recent = [m for m in meals if as_of - timedelta(days=2) <= m.date <= as_of]
    kcal = sum(m.kcal or 0 for m in day)
    protein = sum(m.protein_g or 0 for m in day)
    carb = sum(m.carb_g or 0 for m in day)
    fat = sum(m.fat_g or 0 for m in day)
    alcohol = sum(m.alcohol_units or 0 for m in recent)
    exp = sum(exercise_kcal(w, profile) for w in workouts if w.start.date() == as_of)
    expenditure = profile.tdee_kcal + exp
    weights = [(b.date, b.weight_kg) for b in bodies if b.weight_kg and b.date <= as_of][-15:]
    trend = round(weights[-1][1] - weights[0][1], 2) if len(weights) >= 2 else 0.0
    gkg = protein / max(1.0, profile.mass_kg)
    ckg = carb / max(1.0, profile.mass_kg)
    # Availability is a planning signal, so it has to be readable before the day's session is
    # logged. Carbohydrate that has stayed under the replenishing threshold for three days with
    # training inside that window is low availability on the morning the plan is written, not only
    # in hindsight once the workout has been recorded.
    prior = [m for m in meals if as_of - timedelta(days=3) <= m.date < as_of]
    prior_ckg = sum(m.carb_g or 0 for m in prior) / 3.0 / max(1.0, profile.mass_kg)
    trained = any(as_of - timedelta(days=3) <= w.start.date() < as_of and w.duration_min >= 20
                  for w in workouts)
    if (ckg < 3.0 and exp > 250) or (prior and prior_ckg < 3.0 and trained):
        avail = "low"
    elif ckg > 6.5:
        avail = "high"
    else:
        avail = "adequate"
    fasted = sum(1 for m in meals
                 if as_of - timedelta(days=7) < m.date <= as_of and (m.kcal or 0) == 0
                 and m.slot == "breakfast")
    return NutritionState(
        date=as_of, kcal_intake=round(kcal, 1), protein_g=round(protein, 1),
        carb_g=round(carb, 1), fat_g=round(fat, 1), alcohol_units=round(alcohol, 1),
        tdee_kcal=profile.tdee_kcal, energy_expenditure_kcal=round(expenditure, 1),
        balance_kcal=round(kcal - expenditure, 1), protein_per_kg=round(gkg, 2),
        carb_availability=avail, fasted_days_last_7=fasted,
        weight_kg=(weights[-1][1] if weights else None), weight_trend_14d=trend,
    )


def penalties_for(ctx: DayContext) -> dict[str, float]:
    """Re-derive the penalty budget from an assembled context.

    `build_signals` computes penalties from raw records before a context exists; tools and
    reports start from a context instead, so the same field mapping lives here to keep the two
    views from drifting apart.
    """
    s, l, c, n = ctx.signals, ctx.load, ctx.calendar, ctx.nutrition_state
    return rd.penalties(
        hrv_delta_sd=s.hrv_delta_sd, rhr_delta_bpm=s.rhr_delta_bpm,
        sleep_debt_min=s.sleep_debt_min, sleep_min_last=s.sleep_min_last,
        sleep_need_min=s.sleep_need_min, acwr=l.acwr, monotony=l.monotony,
        weekly_delta_pct=l.weekly_delta_pct, meeting_min=c.meeting_min,
        travel=c.travel, late_finish=c.late_finish is not None,
        balance_kcal=n.balance_kcal, protein_per_kg=n.protein_per_kg,
        alcohol_units=n.alcohol_units, symptoms=s.symptoms,
    )


def build_context(db: Database, day: date, profile: Profile | None = None,
                  horizon_days: int = 7) -> DayContext:
    if profile is None:
        import json

        raw = db.meta_get("profile")
        if not raw:
            raise ValueError("no profile stored; run `coach ingest` first")
        profile = Profile.model_validate_json(raw)

    since = day - timedelta(days=120)
    sleep = db.typed_records("sleep", since, day)
    workouts = db.typed_records("workout", since, day)
    events = db.typed_records("calendar", since, day + timedelta(days=horizon_days))
    # A race is worth seeing long before the day itself: a taper cannot be planned out of a seven
    # day calendar window, so the race scan gets its own, much longer reach.
    race_events = db.typed_records("calendar", day - timedelta(days=30),
                                   day + timedelta(days=RACE_LOOKAHEAD_DAYS))
    meals = db.typed_records("meal", day - timedelta(days=30), day)
    bodies = db.typed_records("body", day - timedelta(days=30), day)
    notes = db.typed_records("note", day - timedelta(days=30), day)

    l = load_f.build_load_state(workouts, profile, day)
    window = cal.window_for(events, day, horizon_days=horizon_days, include_future=True)
    n = build_nutrition(meals, workouts, bodies, profile, day)
    s = build_signals(sleep, notes, l, window, n, profile, day)

    from ..schema.context import DecisionSummary

    recent = db.recent_summaries(day, n=14)
    limits = list(profile.injuries) + list(profile.medications) + list(profile.dietary)
    return DayContext(
        date=day, profile=profile, signals=s, load=l, calendar=window,
        nutrition_state=n, recent=recent, limits=limits,
        week_target_sessions=profile.weekly_sessions_target,
        days_to_race=cal.race_days_ahead(race_events, day),
        days_since_race=cal.race_days_since(race_events, day),
        generated_at=datetime.now(),
    )


__all__ = [
    "build_context", "build_signals", "build_nutrition", "exercise_kcal",
    "LoadState", "NutritionState", "Signals",
]
