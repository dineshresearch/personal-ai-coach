"""How faithfully the athlete does what the coach asked — and what that costs them.

A plan only has consequences once a human carries it out. Each policy below turns a committed
`DayPlan` into the session, meals and night that actually get recorded, so the arms are compared
on behaviour a person could plausibly have rather than on the paper plan.
"""
from __future__ import annotations

from dataclasses import dataclass

from ...rules.fixes import ZONE_HR


def _clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


ZONES = ["z1", "z2", "z3", "z4", "z5"]


@dataclass
class Adherence:
    """A behaviour profile applied to every prescribed day.

    `follow_rate` is the share of days executed as written. The rest are not merely skipped: an
    over-reaching athlete substitutes their own harder session, which is the failure mode a
    coach most needs the system to survive.
    """

    name: str
    follow_rate: float = 1.0
    skip_rate: float = 0.0        # of the ignored days, this share trains nothing at all
    duration_scale: float = 1.0   # followed days run this multiple of the plan
    zone_bias: int = 0            # steps up (+) or down (-) the zone ladder when improvising
    rpe_bias: float = 0.0         # perceived effort added to whatever was asked
    kcal_error: float = 0.0       # fractional overshoot (+) or undershoot (-) of the target
    sleep_hours_bias: float = 0.0
    sleep_hours_sd: float = 0.35
    notes: str = ""


def zone_shift(zone: str, steps: int) -> str:
    if zone not in ZONES:
        return zone
    return ZONES[_clamp(ZONES.index(zone) + steps, 0, len(ZONES) - 1)]


EXACT = Adherence(
    name="exact",
    notes="executes the plan as written; the reference case for what the plan alone achieves")
SLOPPY = Adherence(
    name="sloppy", follow_rate=0.75, skip_rate=0.45, duration_scale=0.9, kcal_error=-0.08,
    sleep_hours_bias=-0.4,
    notes="shortens sessions, under-eats on busy days, loses about half an hour of sleep")
OVERREACH = Adherence(
    name="overreach", follow_rate=0.55, skip_rate=0.10, duration_scale=1.20, zone_bias=1,
    rpe_bias=1.0, kcal_error=0.05, sleep_hours_bias=-0.6,
    notes="lengthens whatever is prescribed and pushes the zone up; the classic self-coach")
UNDERTRAIN = Adherence(
    name="undertrain", follow_rate=0.45, skip_rate=0.55, duration_scale=0.75, zone_bias=-1,
    rpe_bias=-0.5, kcal_error=0.02,
    notes="drops most quality work and jogs the easy days; adaptation stalls")

PROFILES = (EXACT, SLOPPY, OVERREACH, UNDERTRAIN)


def by_name(name: str) -> Adherence:
    for profile in PROFILES:
        if profile.name == name:
            return profile
    raise KeyError(f"unknown adherence policy {name!r}; choices are {', '.join(names())}")


def names() -> list[str]:
    return [p.name for p in PROFILES]


def realized_session(plan, profile: Adherence, rng, *, max_hr_bpm: float,
                     rest_hr: float = 55.0) -> dict | None:
    """The workout fields that end up in the records, or None when nothing was done.

    The load engine, not this module, decides what the session cost: these are the numbers a
    watch would have written down.
    """
    t = plan.training
    if t is None:
        return None
    if rng.random() < profile.follow_rate:
        minutes = int(_clamp(t.duration_min * profile.duration_scale
                             + rng.gauss(0, 0.04 * t.duration_min), 10, 240))
        zone = t.zone if t.zone in ZONE_HR else "z2"
    elif rng.random() < profile.skip_rate:
        return None                                   # day quietly skipped
    else:
        # Improvised session: the athlete's own idea of what a training day looks like.
        zone = zone_shift(t.zone if t.zone in ZONE_HR else "z2", profile.zone_bias)
        minutes = int(_clamp(t.duration_min * (1.30 + 0.20 * rng.random()), 25, 150))
    frac = ZONE_HR.get(zone, 0.74)
    avg_hr = int(_clamp(max_hr_bpm * frac + rng.gauss(0, 2.0), rest_hr + 5, max_hr_bpm))
    rpe = int(_clamp(1 + 9 * max(0.0, frac - 0.55) / 0.45 + profile.rpe_bias
                     + rng.gauss(0, 0.5), 1, 10))
    return {"type": t.type, "duration_min": minutes, "zone": zone, "avg_hr": avg_hr,
            "max_hr": int(min(max_hr_bpm, avg_hr * 1.08)), "rpe": rpe}


def realized_intake(plan, profile: Adherence, rng) -> tuple[float, float]:
    """(kcal, protein_g) actually logged against the day's target."""
    scale = 1.0 + profile.kcal_error
    kcal = plan.nutrition.kcal * (scale + rng.gauss(0, 0.03))
    protein = plan.nutrition.protein_g * (scale + rng.gauss(0, 0.04))
    return round(kcal, 0), round(protein, 0)


def realized_sleep(plan, profile: Adherence, rng) -> tuple[int, float]:
    """(minutes asleep, awakenings) for the night the plan is protecting."""
    target_h = plan.recovery.sleep_target_min / 60.0
    hours = _clamp(target_h + profile.sleep_hours_bias + rng.gauss(0, profile.sleep_hours_sd),
                   3.5, 10.0)
    awakenings = max(0.0, (target_h - hours) * 1.4 + rng.gauss(0.6, 0.4))
    return int(hours * 60), round(awakenings, 1)
