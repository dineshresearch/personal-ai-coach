"""Sleep and autonomic features: debt, efficiency, consistency, HRV / RHR baselines."""
from __future__ import annotations

import math
from datetime import date, datetime, timedelta

from ..schema.records import SleepSession


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _sd(xs):
    if len(xs) < 2:
        return 0.0
    m = _mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def index_by_date(sleep: list[SleepSession]) -> dict[date, SleepSession]:
    return {s.date: s for s in sleep}


def sleep_debt_min(sleep: list[SleepSession], need_min: int, window: int = 7,
                   as_of: date | None = None) -> float:
    """Cumulative sleep lost against need over the trailing window; positive means in debt."""
    xs = [s for s in sleep if as_of is None or s.date <= as_of]
    xs = xs[-window:]
    if not xs:
        return 0.0
    return round(sum(max(0.0, need_min - s.total_min) for s in xs), 1)


def mean_sleep_min(sleep: list[SleepSession], window: int = 7,
                   as_of: date | None = None) -> float:
    xs = [s for s in sleep if as_of is None or s.date <= as_of][-window:]
    return round(_mean([s.total_min for s in xs]), 1) if xs else 0.0


def sleep_consistency(sleep: list[SleepSession], window: int = 7) -> float:
    """0..1, 1 = perfectly regular bedtime (sd of bedtime minutes mapped to circle)."""
    xs = sleep[-window:]
    if len(xs) < 2:
        return 1.0
    angles = [((b.bedtime.hour * 60 + b.bedtime.minute) / 1440.0) * 2 * math.pi for b in xs]
    c = _mean([math.cos(a) for a in angles])
    s = _mean([math.sin(a) for a in angles])
    return round(math.hypot(c, s), 3)


def stage_pct(s: SleepSession | None) -> dict[str, float]:
    if not s or not s.total_min:
        return {"rem": 0.0, "light": 0.0, "deep": 0.0, "wake": 0.0}
    return {k: round(100.0 * v / max(1, s.total_min), 1) for k, v in s.stages.items()}


def _baseline(series: list[float], window: int = 28) -> tuple[float, float]:
    xs = series[-window:]
    return round(_mean(xs), 2), round(_sd(xs), 2)


def hrv_stats(sleep: list[SleepSession], as_of: date | None = None,
              window: int = 28) -> tuple[float | None, float | None, float]:
    """Returns (latest, baseline_mean, delta_sd)."""
    xs = [s.hrv_overnight_ms for s in sleep
          if s.hrv_overnight_ms and (as_of is None or s.date <= as_of)]
    if not xs:
        return None, None, 0.0
    latest = xs[-1]
    base_mean, base_sd = _baseline(xs[:-1] if len(xs) > 1 else xs, window)
    if base_sd <= 0:
        base_sd = max(1.0, 0.06 * base_mean)
    return round(latest, 1), base_mean, round((latest - base_mean) / base_sd, 2)


def rhr_stats(sleep: list[SleepSession], as_of: date | None = None,
              window: int = 28) -> tuple[float | None, float | None, float]:
    xs = [s.resting_hr_bpm for s in sleep
          if s.resting_hr_bpm and (as_of is None or s.date <= as_of)]
    if not xs:
        return None, None, 0.0
    latest = xs[-1]
    base_mean, base_sd = _baseline(xs[:-1] if len(xs) > 1 else xs, window)
    return round(latest, 1), base_mean, round(latest - base_mean, 1)


def last_session(sleep: list[SleepSession], as_of: date | None = None) -> SleepSession | None:
    xs = [s for s in sleep if as_of is None or s.date <= as_of]
    return xs[-1] if xs else None
