"""Training-load features: TRIMP, session-RPE, acute:chronic workload ratio, monotony."""
from __future__ import annotations

import math
from datetime import date, timedelta

from ..schema.context import LoadState
from ..schema.records import Profile, Workout

QUALITY_TYPES = {"hiit", "match"}
DENSITY_QUALITY_RPE = 8


def _banister(intensity_ratio: float) -> float:
    return 0.64 * math.exp(1.92 * intensity_ratio)


def trimp(workout: Workout, max_hr: int, resting_hr: int = 55) -> float:
    """Banister TRIMP from heart-rate reserve; falls back to duration-weighted effort."""
    if workout.trimp is not None:
        return float(workout.trimp)
    if workout.avg_hr:
        ratio = (workout.avg_hr - resting_hr) / max(1.0, max_hr - resting_hr)
        ratio = min(1.35, max(0.0, ratio))
        return round(workout.duration_min * _banister(ratio), 2)
    if workout.rpe:
        return round(workout.duration_min * workout.rpe * 0.85, 2)
    return round(workout.duration_min * 3.0, 2)


def session_load(workout: Workout, max_hr: int, resting_hr: int = 55) -> float:
    """Session load: HR-TRIMP, corrected upward when perceived effort contradicts the watch."""
    base = trimp(workout, max_hr, resting_hr)
    if workout.rpe and workout.duration_min:
        srpe = workout.duration_min * workout.rpe
        if srpe > base * 1.6:
            return round(max(base, srpe * 0.75), 2)
    return base


def is_quality(workout: Workout) -> bool:
    if workout.type in QUALITY_TYPES:
        return True
    if workout.rpe and workout.rpe >= DENSITY_QUALITY_RPE:
        return True
    if workout.type == "zone2":
        return False
    return bool(workout.avg_hr and workout.max_hr and workout.avg_hr >= 0.92 * workout.max_hr)


def daily_load_map(workouts: list[Workout], profile: Profile) -> dict[date, float]:
    out: dict[date, float] = {}
    for w in workouts:
        d = w.start.date()
        out[d] = round(out.get(d, 0.0) + session_load(w, profile.max_hr_bpm), 2)
    return out


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _sd(xs: list[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def _slope(xs: list[float]) -> float:
    n = len(xs)
    if n < 3:
        return 0.0
    xm = (n - 1) / 2
    ym = _mean(xs)
    den = sum((i - xm) ** 2 for i in range(n))
    return _sum((i - xm) * (ys - ym) for i, ys in zip(range(n), xs)) / den if den else 0.0


def _sum(xs) -> float:
    return float(sum(xs))


def acwr(daily: list[float], acute: int = 7, chronic: int = 28) -> float:
    a = _mean(daily[-acute:]) if len(daily) >= 1 else 0.0
    c = _mean(daily[-chronic:]) if len(daily) >= chronic else _mean(daily)
    if c <= 0:
        return 1.0 if a <= 0 else 2.0
    return round(a / c, 3)


def monotony(daily: list[float], window: int = 7) -> float:
    w = daily[-window:]
    s = _sd(w)
    return round(_mean(w) / s, 3) if s > 1e-6 else (9.99 if _mean(w) > 0 else 0.0)


def build_load_state(
    workouts: list[Workout],
    profile: Profile,
    until: date,
    prev_decisions: dict[date, str] | None = None,
) -> LoadState:
    loads = daily_load_map(workouts, profile)
    start = until - timedelta(days=90)
    series, dates = [], []
    d = start
    while d <= until:
        dates.append(d)
        series.append(loads.get(d, 0.0))
        d += timedelta(days=1)

    week = series[-7:]
    prev_week = series[-14:-7]
    weekly = sum(week)
    prev_weekly = sum(prev_week)
    delta = ((weekly - prev_weekly) / prev_weekly * 100.0) if prev_weekly > 0 else (
        100.0 if weekly > 0 else 0.0
    )

    week_dates = dates[-7:]
    week_workouts = [w for w in workouts if w.start.date() in set(week_dates)]
    quality_days = {w.start.date() for w in week_workouts if is_quality(w)}
    last_quality_ago = None
    for i in range(1, 30):
        dd = until - timedelta(days=i)
        if any(is_quality(w) for w in workouts if w.start.date() == dd):
            last_quality_ago = i - 1
            break
    rest_days = sum(1 for dd in week_dates if loads.get(dd, 0.0) <= 0.0)

    chronic28 = series[-28:]
    return LoadState(
        acute_load=round(_mean(week), 2),
        chronic_load=round(_mean(series[-28:]), 2),
        acwr=acwr(series),
        monotony=monotony(series),
        strain=round(monotony(series) * weekly, 1),
        weekly_load=round(weekly, 1),
        prev_weekly_load=round(prev_weekly, 1),
        weekly_delta_pct=round(delta, 1),
        sessions_this_week=sum(1 for dd in week_dates if loads.get(dd, 0.0) > 0),
        rest_days_this_week=rest_days,
        quality_days_last_7=len(quality_days),
        last_quality_days_ago=last_quality_ago,
        daily_load=[round(x, 1) for x in series[-28:]],
        fitness_trend_28d=round(_slope(chronic28), 3),
    )
