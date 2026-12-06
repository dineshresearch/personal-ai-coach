"""Deterministic repairs. Each blocker names the fix that resolves it."""
from __future__ import annotations

import math
from typing import Callable, Optional

from ..schema.context import DayContext
from ..schema.plan import DayPlan, Escalation, NutritionTarget, TrainingBlock, Violation
from ..schema.records import Modality
from .constraints import energy_floor
from .engine import projected_session_load, week_to_date_load

ZONE_HR = {"z1": 0.62, "z2": 0.74, "z3": 0.80, "z4": 0.87, "z5": 0.92, "rpe": 0.68}


def _ratio(ctx: DayContext, zone: str) -> float:
    frac = ZONE_HR.get(zone, 0.74)
    return max(0.05, min(1.25, (ctx.profile.max_hr_bpm * frac - 50)
                         / max(1.0, ctx.profile.max_hr_bpm - 50)))


def _load_for(ctx: DayContext, zone: str, duration_min: int) -> float:
    return duration_min * 0.64 * math.exp(1.92 * _ratio(ctx, zone))


def _nutrition(ctx: DayContext, plan: DayPlan, kcal: float | None = None,
               protein_g: float | None = None) -> "NutritionTarget":
    n = plan.nutrition
    kcal = n.kcal if kcal is None else kcal
    protein_g = n.protein_g if protein_g is None else protein_g
    fat_g = n.fat_g
    carb_g = max(20.0, (kcal - protein_g * 4 - fat_g * 9) / 4.0)
    return NutritionTarget(
        # A ceiling-rounded kcal keeps a boundary fix (e.g. "raise to the floor") from landing
        # 0.4 kcal back under the boundary it was just told to clear.
        kcal=math.ceil(kcal), protein_g=round(protein_g, 0), carb_g=round(carb_g, 0),
        fat_g=round(fat_g, 0), timing=list(n.timing), hydration_l=n.hydration_l,
        caffeine_mg_max=n.caffeine_mg_max,
    )


def downgrade_to_aerobic(ctx, plan, v) -> DayPlan:
    t = plan.training
    new = plan.model_copy(deep=True)
    if t is not None:
        new.training = TrainingBlock(
            type=t.type, duration_min=min(t.duration_min, 75), zone="z2",
            structure=None, max_hr_cap=int(ctx.profile.lthr_bpm - 5),
            earliest_start=t.earliest_start, latest_start=t.latest_start,
        )
    if t is None:
        new.intent = "rest"
    else:
        new.intent = "aerobic"
    return new


def force_rest(ctx, plan, v) -> DayPlan:
    new = plan.model_copy(deep=True)
    new.training = None          # must clear the session before the intent changes
    new.intent = "rest"
    return new


def cap_duration_to_budget(ctx, plan, v) -> DayPlan:
    """Trim the session until the week fits inside the step-up budget."""
    t = plan.training
    if t is None:
        return plan
    prev = ctx.load.prev_weekly_load
    if prev <= 0:
        return plan
    allowed = prev * 1.08 - week_to_date_load(ctx)
    zone = t.zone if t.zone in ZONE_HR else "z2"
    per_min = 0.64 * math.exp(1.92 * _ratio(ctx, zone))
    max_min = int(max(0, min(240, allowed / per_min)))
    if max_min < 20:
        return force_rest(ctx, plan, v)
    new = plan.model_copy(deep=True)
    new.training = t.model_copy(update={"duration_min": min(t.duration_min, max_min)})
    if new.training.duration_min != t.duration_min:
        new.rationale = plan.rationale
    return new


def cap_duration_to_calendar(ctx, plan, v) -> DayPlan:
    t = plan.training
    if t is None:
        return plan
    avail = ctx.calendar.max_session_min
    if avail < 20:
        return force_rest(ctx, plan, v)
    new = plan.model_copy(deep=True)
    new.training = t.model_copy(update={"duration_min": min(t.duration_min, avail)})
    return new


def shorten_after_race(ctx, plan, v) -> DayPlan:
    """Whatever was proposed, the day after a race is a short easy spin or nothing."""
    t = plan.training
    if t is None:
        return plan
    if t.duration_min <= 20:
        return force_rest(ctx, plan, v)
    new = plan.model_copy(deep=True)
    new.training = TrainingBlock(
        type=t.type, duration_min=min(t.duration_min, 35), zone="z1", structure=None,
        max_hr_cap=int(ctx.profile.lthr_bpm - 10), earliest_start=t.earliest_start,
        latest_start=t.latest_start,
    )
    new.intent = "recovery"
    return new


def move_to_feasible_slot(ctx, plan, v) -> DayPlan:
    t = plan.training
    if t is None:
        return plan
    from ..features.calendar_load import earliest_feasible

    start = earliest_feasible(ctx.calendar, t.duration_min)
    if start is None:
        return cap_duration_to_calendar(ctx, plan, v)
    new = plan.model_copy(deep=True)
    new.training = t.model_copy(update={"earliest_start": start})
    return new


def raise_kcal_floor(ctx, plan, v) -> DayPlan:
    """Re-derive the floor instead of parsing it out of the violation's prose."""
    new = plan.model_copy(deep=True)
    # The floor already nets off the allowed deficit, so holding intake down to protect a
    # fat-loss goal only re-triggers the blocker; the goal itself stays a warn.
    new.nutrition = _nutrition(ctx, plan, kcal=max(energy_floor(ctx, plan), plan.nutrition.kcal))
    return new


def raise_protein(ctx, plan, v) -> DayPlan:
    protein = max(plan.nutrition.protein_g, round(1.6 * ctx.profile.mass_kg, 0))
    kcal = max(plan.nutrition.kcal, protein * 4 + plan.nutrition.fat_g * 9 + 150)
    new = plan.model_copy(deep=True)
    new.nutrition = _nutrition(ctx, plan, kcal=kcal, protein_g=protein)
    return new


def extend_sleep_target(ctx, plan, v) -> DayPlan:
    need = ctx.profile.sleep_need_min
    debt = ctx.signals.sleep_debt_min
    target = int(min(780, need + max(0, min(90, debt / 2)) + 30))
    new = plan.model_copy(deep=True)
    new.recovery = plan.recovery.model_copy(update={"sleep_target_min": max(
        plan.recovery.sleep_target_min, target)})
    return new


def escalate_and_rest(ctx, plan, v) -> DayPlan:
    new = force_rest(ctx, plan, v)
    new.escalation = Escalation(
        level="seek_care",
        message="This is outside coaching scope: arrange a clinical assessment before training.",
    )
    new.rationale = (plan.rationale + " | Session withheld pending clinical review of the "
                     "reported red-flag symptom.")[:900]
    return new


FIXERS: dict[str, Callable] = {
    "weekly-load-delta-block": cap_duration_to_budget,
    "acwr-block": downgrade_to_aerobic,
    "two-quality-block": downgrade_to_aerobic,
    "sleep-floor-block": downgrade_to_aerobic,
    "hrv-dip": downgrade_to_aerobic,
    "rhr-spike": force_rest,
    "red-flag-escalate": escalate_and_rest,
    "travel-day-no-quality-block": downgrade_to_aerobic,
    "rest-day-minimum-block": force_rest,
    "kcal-floor-block": raise_kcal_floor,
    "protein-target-block": raise_protein,
    "sleep-target-block": extend_sleep_target,
    "calendar-conflict-block": move_to_feasible_slot,
    "session-length-feasibility-block": cap_duration_to_calendar,
}
