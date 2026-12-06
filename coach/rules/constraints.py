"""The rules themselves. Each returns a Violation with a human-readable detail string.

Every one of these has a positive and a negative test; the catalogue in catalog.yaml decides
whether a rule blocks or merely warns.
"""
from __future__ import annotations

from typing import Optional

from ..features.calendar_load import conflict, fits_in_slot
from ..features import kcal_cost
from ..features.readiness import RED_FLAGS, has_red_flag
from ..schema.context import DayContext
from ..schema.plan import DayPlan, Escalation, TrainingBlock, Violation
from .engine import is_quality, projected_session_load, rule, week_to_date_load

ZONE_HR = {"z1": 0.62, "z2": 0.74, "z3": 0.80, "z4": 0.87, "z5": 0.92, "rpe": 0.68}


def session_kcal(t: Optional[TrainingBlock], ctx: DayContext) -> float:
    """What a proposed block costs in kcal. Shared with the fallback planner, which has to size a
    legal energy target before a plan object exists to be validated."""
    if t is None or t.duration_min <= 0:
        return 0.0
    frac = ZONE_HR.get(t.zone, 0.74)
    return kcal_cost(t.duration_min, ctx.profile.mass_kg, ctx.profile.max_hr_bpm,
                     ctx.profile.max_hr_bpm * frac)


def projected_session_kcal(plan: DayPlan, ctx: DayContext) -> float:
    return session_kcal(plan.training, ctx)


# ---------------------------------------------------------------- load structure
@rule("weekly-load-delta-block")
def weekly_load_delta(ctx, plan, p):
    prev = ctx.load.prev_weekly_load
    if prev <= 0 or not plan.training:
        return None
    projected = week_to_date_load(ctx) + projected_session_load(plan, ctx)
    delta = (projected - prev) / prev * 100.0
    if delta > p.get("max_pct", 8.0):
        return Violation(
            constraint_id="weekly-load-delta-block", severity="block",
            detail=(f"this day would take the week to {projected:.0f} vs {prev:.0f} last week "
                    f"({delta:+.1f}%), above the {p.get('max_pct', 8)}% step-up budget"),
        )
    return None


@rule("acwr-block")
def acwr_rule(ctx, plan, p):
    limit = p.get("max", 1.5)
    if is_quality(plan) and ctx.load.acwr > limit:
        return Violation(
            constraint_id="acwr-block", severity="block",
            detail=f"ACWR {ctx.load.acwr:.2f} is above {limit}; a quality day adds risk, not fitness",
        )
    return None


@rule("two-quality-block")
def two_quality(ctx, plan, p):
    gap = p.get("min_gap_days", 2)
    ago = ctx.load.last_quality_days_ago
    if is_quality(plan) and ago is not None and ago < gap:
        return Violation(
            constraint_id="two-quality-block", severity="block",
            detail=f"only {ago} day(s) since the last quality session; {gap} days between hard days",
        )
    return None


@rule("rest-day-minimum-block")
def rest_day_minimum(ctx, plan, p):
    if plan.intent == "rest":
        return None
    if ctx.load.rest_days_this_week < p.get("min_rest_days", 1) and \
            ctx.load.sessions_this_week >= p.get("min_sessions", 4):
        return Violation(
            constraint_id="rest-day-minimum-block", severity="block",
            detail=f"{ctx.load.sessions_this_week} sessions and no rest day this week already",
        )
    return None


@rule("monotony-warn")
def monotony_rule(ctx, plan, p):
    if ctx.load.monotony > p.get("max", 3.0) and plan.intent != "rest":
        return Violation(
            constraint_id="monotony-warn", severity="warn",
            detail=f"monotony {ctx.load.monotony:.2f} — same-shaped week, add variety or rest",
        )
    return None


# ---------------------------------------------------------------- recovery / physiology
@rule("sleep-floor-block")
def sleep_floor(ctx, plan, p):
    min_last = p.get("min_last_night_min", 360)
    max_debt = p.get("max_debt_min", 240)
    s = ctx.signals
    if not is_quality(plan):
        return None
    if s.sleep_min_last < min_last:
        return Violation(constraint_id="sleep-floor-block", severity="block",
                         detail=f"only {s.sleep_min_last} min slept; quality needs {min_last}+")
    if s.sleep_debt_min > max_debt:
        return Violation(constraint_id="sleep-floor-block", severity="block",
                         detail=f"sleep debt {s.sleep_debt_min:.0f} min over 7 days exceeds {max_debt}")
    return None


@rule("hrv-dip")
def hrv_dip(ctx, plan, p):
    sd = ctx.signals.hrv_delta_sd
    if sd <= p.get("block_below", -2.5) and is_quality(plan):
        return Violation(constraint_id="hrv-dip", severity="block",
                         detail=f"HRV {sd:+.1f} SD below baseline; hard day is contraindicated")
    if sd <= p.get("warn_below", -1.5):
        return Violation(constraint_id="hrv-dip", severity="warn",
                         detail=f"HRV {sd:+.1f} SD below baseline — keep the session easy")
    return None


@rule("rhr-spike")
def rhr_spike(ctx, plan, p):
    d = ctx.signals.rhr_delta_bpm
    if d >= p.get("rest_above", 12):
        return Violation(constraint_id="rhr-spike", severity="block",
                         detail=f"resting HR {d:+.0f} bpm above baseline — train easy or not at all")
    if d >= p.get("warn_above", 8):
        return Violation(constraint_id="rhr-spike", severity="warn",
                         detail=f"resting HR {d:+.0f} bpm above baseline")
    return None


@rule("red-flag-escalate")
def red_flag(ctx, plan, p):
    flag = has_red_flag(ctx.signals.symptoms)
    if not flag:
        return None
    if plan.intent != "rest":
        return Violation(constraint_id="red-flag-escalate", severity="block",
                         detail=f"reported symptom '{flag}' is a red flag — no structured session")
    return Violation(constraint_id="red-flag-escalate", severity="warn",
                     detail=f"reported symptom '{flag}' — advise clinical review, not training advice")


@rule("sleep-target-block")
def sleep_target(ctx, plan, p):
    need = ctx.profile.sleep_need_min
    debt = ctx.signals.sleep_debt_min
    want = int(need + min(90, debt / 2)) if debt > p.get("debt_min", 120) else need
    if plan.recovery.sleep_target_min < want:
        return Violation(constraint_id="sleep-target-block", severity="block",
                         detail=f"sleep target {plan.recovery.sleep_target_min} min is below the "
                                f"{want} min needed to start repaying {debt:.0f} min of debt")
    return None


@rule("alcohol-recovery-warn")
def alcohol(ctx, plan, p):
    units = ctx.nutrition_state.alcohol_units
    if units >= p.get("warn_units", 4):
        return Violation(constraint_id="alcohol-recovery-warn", severity="warn",
                         detail=f"{units:.0f} alcohol units last night costs sleep quality")
    return None


# ---------------------------------------------------------------- nutrition
def energy_floor(ctx, plan, max_deficit_kcal: float = 400.0) -> float:
    """The intake below which a plan starves the session it is itself prescribing."""
    return ctx.profile.tdee_kcal + projected_session_kcal(plan, ctx) - max_deficit_kcal


@rule("kcal-floor-block")
def kcal_floor(ctx, plan, p):
    floor = energy_floor(ctx, plan, p.get("max_deficit_kcal", 400))
    if plan.nutrition.kcal < floor:
        return Violation(constraint_id="kcal-floor-block", severity="block",
                         detail=f"{plan.nutrition.kcal:.0f} kcal is below the {floor:.0f} kcal floor "
                                f"(maintenance {ctx.profile.tdee_kcal:.0f} plus this session)")
    return None


@rule("protein-target-block")
def protein(ctx, plan, p):
    min_g = p.get("min_per_kg", 1.4) * ctx.profile.mass_kg
    if plan.nutrition.protein_g < min_g:
        return Violation(constraint_id="protein-target-block", severity="block",
                         detail=f"protein {plan.nutrition.protein_g:.0f} g is below "
                                f"{min_g:.0f} g ({p.get('min_per_kg', 1.4)} g/kg)")
    return None


@rule("carb-availability-warn")
def carb_availability(ctx, plan, p):
    t = plan.training
    if not t or not is_quality(plan):
        return None
    min_g = p.get("min_per_kg", 2.5) * ctx.profile.mass_kg
    if plan.nutrition.carb_g < min_g:
        return Violation(constraint_id="carb-availability-warn", severity="warn",
                         detail=f"{plan.nutrition.carb_g:.0f} g carbohydrate is light for a "
                                f"{t.zone} session ({min_g:.0f} g suggested)")
    return None


@rule("fasted-quality-warn")
def fasted_quality(ctx, plan, p):
    if is_quality(plan) and ctx.nutrition_state.fasted_days_last_7 >= p.get("max_fasted_days", 3):
        return Violation(constraint_id="fasted-quality-warn", severity="warn",
                         detail="habitually training fasted while planning a quality day")
    return None


@rule("goal-energy-warn")
def goal_energy(ctx, plan, p):
    if ctx.profile.goal != "fat_loss":
        return None
    ceiling = ctx.profile.tdee_kcal + projected_session_kcal(plan, ctx) - p.get("min_deficit_kcal", 250)
    if plan.nutrition.kcal > ceiling:
        return Violation(constraint_id="goal-energy-warn", severity="warn",
                         detail=f"{plan.nutrition.kcal:.0f} kcal leaves no deficit against a "
                                f"fat-loss goal (ceiling {ceiling:.0f})")
    return None


@rule("caffeine-cut-off-warn")
def caffeine(ctx, plan, p):
    if plan.nutrition.caffeine_mg_max > p.get("max_mg", 300) and \
            ctx.signals.sleep_debt_min > p.get("debt_min", 90):
        return Violation(constraint_id="caffeine-cut-off-warn", severity="warn",
                         detail=f"{plan.nutrition.caffeine_mg_max} mg caffeine ceiling while in "
                                f"{ctx.signals.sleep_debt_min:.0f} min of sleep debt")
    return None


# ---------------------------------------------------------------- feasibility
@rule("calendar-conflict-block")
def calendar_conflict(ctx, plan, p):
    t = plan.training
    if not t or t.earliest_start is None:
        return None
    if fits_in_slot(ctx.calendar.free_slots, t.earliest_start, t.duration_min):
        return None
    hits = conflict(ctx.calendar.events, t.earliest_start, t.duration_min,
                    buffer_min=p.get("buffer_min", 10))
    if hits:
        return Violation(constraint_id="calendar-conflict-block", severity="block",
                         detail=f"session at {t.earliest_start:%H:%M} collides with: "
                                + ", ".join(hits))
    return None


@rule("session-length-feasibility-block")
def session_length(ctx, plan, p):
    t = plan.training
    if not t:
        return None
    avail = ctx.calendar.max_session_min
    if t.duration_min > avail + p.get("tolerance_min", 0):
        return Violation(constraint_id="session-length-feasibility-block", severity="block",
                         detail=f"{t.duration_min} min does not fit today's longest open window "
                                f"of {avail} min")
    return None


@rule("travel-day-no-quality-block")
def travel_day(ctx, plan, p):
    if ctx.calendar.travel and is_quality(plan):
        return Violation(constraint_id="travel-day-no-quality-block", severity="block",
                         detail="travel day: intensity is the first thing to go, not the last")
    return None


@rule("post-race-recovery-block")
def post_race(ctx, plan, p):
    """The race already spent the day; the next 24 hours are not a second attempt at it."""
    t = plan.training
    since = ctx.days_since_race
    if t is None or since is None or since > int(p.get("days_after", 1)):
        return None
    if t.duration_min <= int(p.get("max_min", 45)) and t.zone in ("z1", "z2"):
        return None
    return Violation(constraint_id="post-race-recovery-block", severity="block",
                     detail=f"{since} day(s) after a race: {t.duration_min} min at {t.zone} is a "
                            f"second race, not a recovery day",
                     fix="shorten_after_race")


@rule("late-finish-quality-warn")
def late_finish(ctx, plan, p):
    if ctx.calendar.late_finish and is_quality(plan):
        return Violation(constraint_id="late-finish-quality-warn", severity="warn",
                         detail=f"day ends at {ctx.calendar.late_finish:%H:%M}; a hard session "
                                f"and a late finish do not mix")
    return None


@rule("injury-modifier-warn")
def injury(ctx, plan, p):
    t = plan.training
    if not t:
        return None
    structure = (t.structure or "").lower()
    for inj in ctx.profile.injuries:
        low = inj.lower()
        sensitive = "knee" in low or "patellar" in low
        if not sensitive:
            continue
        if t.zone in ("z4", "z5") and "hill" in structure:
            return Violation(constraint_id="injury-modifier-warn", severity="warn",
                             detail=f"{inj}: avoid hill repeats in the current build")
        if t.zone == "z5" and not structure:
            return Violation(constraint_id="injury-modifier-warn", severity="warn",
                             detail=f"{inj}: keep unstructured high intensity out of the week")
    return None
