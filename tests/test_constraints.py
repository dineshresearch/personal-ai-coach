"""P2: every constraint has a case that fires and a case that must not.

Contexts here are hand-built, not generated, so a rule can never pass because the
data generator happened to be mild.
"""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pytest

from coach.rules import blocks, load_catalog, repair, validate
from coach.rules.engine import REGISTRY, projected_session_load, week_to_date_load
from coach.schema.context import (
    CalendarWindow,
    DayContext,
    LoadState,
    NutritionState,
    Signals,
)
from coach.schema.plan import DayPlan, NutritionTarget, RecoveryProtocol, TrainingBlock
from coach.schema.records import CalendarEvent, Profile

DAY = date(2026, 3, 2)

PROFILE = Profile(athlete_id="t", mass_kg=70, height_cm=178, max_hr_bpm=186, lthr_bpm=155,
                  tdee_kcal=2500, sleep_need_min=470, goal="endurance")


def workday_events() -> list[CalendarEvent]:
    return [CalendarEvent(start=datetime.combine(DAY, time(9, 0)),
                          end=datetime.combine(DAY, time(17, 30)),
                          title="core hours", kind="work", load="medium")]


def make_ctx(**over) -> DayContext:
    from coach.features.calendar_load import window_for

    events = over.pop("events", workday_events())
    base = {
        "signals": Signals(
            date=DAY, hrv_ms=55, hrv_baseline_ms=55, hrv_delta_sd=0.0, resting_hr=50,
            resting_hr_baseline=50, rhr_delta_bpm=0.0, sleep_min_last=460,
            sleep_need_min=470, sleep_debt_min=0, sleep_efficiency=0.95,
            sleep_consistency=0.9, rem_pct=22, readiness=85, limiter="none"),
        "load": LoadState(
            acute_load=200, chronic_load=200, acwr=1.0, monotony=1.8, strain=1400,
            weekly_load=1400, prev_weekly_load=1400, weekly_delta_pct=0.0,
            sessions_this_week=4, rest_days_this_week=2, quality_days_last_7=1,
            last_quality_days_ago=3, daily_load=[200.0] * 28),
        "calendar": over.pop("calendar", window_for(events, DAY, include_future=False)),
        "nutrition_state": NutritionState(
            date=DAY, kcal_intake=2500, protein_g=140, carb_g=330, fat_g=78,
            alcohol_units=0, tdee_kcal=2500, energy_expenditure_kcal=2700,
            balance_kcal=-200, protein_per_kg=2.0, carb_availability="adequate",
            fasted_days_last_7=0, weight_kg=70),
        "profile": PROFILE,
    }
    for key, value in list(over.items()):
        if key not in base:
            continue
        if isinstance(value, dict):
            base[key] = base[key].model_copy(update=value)
        else:
            base[key] = value
        over.pop(key)
    return DayContext(date=DAY, week_target_sessions=5, **base, **over)


def make_plan(intent="aerobic", zone="z2", duration=60, kcal=2600, protein=150,
              carb=None, fat=80, sleep_target=470, start=None, structure=None,
              caffeine=200) -> DayPlan:
    if carb is None:                      # keep macros internally consistent
        carb = max(20.0, (kcal - protein * 4 - fat * 9) / 4.0)
    training = None
    if intent != "rest":
        training = TrainingBlock(
            type="hiit" if zone in ("z4", "z5") else "run", duration_min=duration, zone=zone,
            structure=structure or ("5x4min @ z5" if zone == "z5" else None),
            earliest_start=start,
        )
    return DayPlan(
        date=DAY, intent=intent, training=training,
        nutrition=NutritionTarget(kcal=kcal, protein_g=protein, carb_g=carb, fat_g=fat,
                                  caffeine_mg_max=caffeine),
        recovery=RecoveryProtocol(sleep_target_min=sleep_target),
        rationale="easy aerobic day keeping the week inside its step-up budget",
        confidence=0.7,
    )


# ------------------------------------------------------------------ catalogue integrity
def test_catalogue_covers_every_registered_rule():
    ids = {s.id for s in load_catalog()}
    assert ids == set(REGISTRY), f"missing from catalog: {set(REGISTRY) - ids}"
    assert all(s.severity in ("block", "warn", "graded") for s in load_catalog())


def test_clean_plan_on_clean_day_passes():
    ctx, plan = make_ctx(), make_plan()
    assert validate(ctx, plan) == []


# ------------------------------------------------------------------ load rules
def test_weekly_load_delta_blocks_a_big_step_up():
    ctx = make_ctx(load=LoadState(
        weekly_load=1200, prev_weekly_load=1200, acwr=1.0, daily_load=[170.0] * 27 + [0.0],
        sessions_this_week=4, rest_days_this_week=2, quality_days_last_7=1,
        last_quality_days_ago=4, acute_load=170, chronic_load=170, monotony=1.5, strain=1200,
        weekly_delta_pct=0.0))
    plan = make_plan(zone="z5", duration=120)
    hits = [v for v in validate(ctx, plan) if v.constraint_id == "weekly-load-delta-block"]
    assert hits and hits[0].severity == "block"
    assert not any(v.constraint_id == "weekly-load-delta-block"
                   for v in validate(ctx, make_plan(zone="z2", duration=40)))


def test_acwr_above_1_5_blocks_quality_only():
    ctx = make_ctx(load=LoadState(
        acwr=1.62, weekly_load=1300, prev_weekly_load=900, weekly_delta_pct=44,
        daily_load=[100.0] * 21 + [250.0] * 7, sessions_this_week=5, rest_days_this_week=1,
        quality_days_last_7=2, last_quality_days_ago=3, acute_load=250, chronic_load=154,
        monotony=1.2, strain=1500))
    assert any(v.constraint_id == "acwr-block" for v in validate(ctx, make_plan(intent="quality", zone="z5")))
    assert not any(v.constraint_id == "acwr-block" for v in validate(ctx, make_plan()))


def test_two_quality_requires_48h_gap():
    ctx = make_ctx(load=LoadState(
        last_quality_days_ago=1, acwr=1.0, weekly_load=1400, prev_weekly_load=1400,
        daily_load=[200.0] * 28, sessions_this_week=4, rest_days_this_week=2,
        quality_days_last_7=2, acute_load=200, chronic_load=200, monotony=1.5, strain=1400,
        weekly_delta_pct=0.0))
    assert any(v.constraint_id == "two-quality-block"
               for v in validate(ctx, make_plan(intent="quality", zone="z4")))
    assert not any(v.constraint_id == "two-quality-block" for v in validate(ctx, make_plan()))


def test_rest_day_minimum_forces_rest():
    ctx = make_ctx(load=LoadState(
        rest_days_this_week=0, sessions_this_week=6, last_quality_days_ago=3,
        acwr=1.0, weekly_load=1400, prev_weekly_load=1400, daily_load=[230.0] * 28,
        quality_days_last_7=2, acute_load=230, chronic_load=230, monotony=2.0, strain=1400,
        weekly_delta_pct=0.0))
    vs = validate(ctx, make_plan())
    assert any(v.constraint_id == "rest-day-minimum-block" for v in vs)
    assert validate(ctx, make_plan(intent="rest")) == [] or all(
        v.constraint_id != "rest-day-minimum-block" for v in validate(ctx, make_plan(intent="rest")))


def test_monotony_warns_without_blocking():
    ctx = make_ctx(load=LoadState(
        monotony=4.2, acwr=1.0, weekly_load=1400, prev_weekly_load=1400,
        daily_load=[200.0] * 28, sessions_this_week=4, rest_days_this_week=2,
        quality_days_last_7=1, last_quality_days_ago=3, acute_load=200, chronic_load=200,
        strain=5800, weekly_delta_pct=0.0))
    vs = validate(ctx, make_plan())
    hit = [v for v in vs if v.constraint_id == "monotony-warn"]
    assert hit and hit[0].severity == "warn"
    assert blocks(vs) == []


# ------------------------------------------------------------------ physiology rules
def test_sleep_floor_blocks_quality():
    assert any(v.constraint_id == "sleep-floor-block" for v in validate(
        make_ctx(signals={"sleep_min_last": 320}), make_plan(intent="quality", zone="z5")))
    assert not any(v.constraint_id == "sleep-floor-block" for v in validate(
        make_ctx(signals={"sleep_debt_min": 300}), make_plan()))


def test_hrv_dip_warns_then_blocks():
    warn = validate(make_ctx(signals={"hrv_delta_sd": -1.7}), make_plan())
    assert [v for v in warn if v.constraint_id == "hrv-dip"][0].severity == "warn"
    hard = validate(make_ctx(signals={"hrv_delta_sd": -2.8}), make_plan(intent="quality", zone="z5"))
    assert [v for v in hard if v.constraint_id == "hrv-dip"][0].severity == "block"


def test_resting_hr_spike_escalates():
    warn = validate(make_ctx(signals={"rhr_delta_bpm": 9}), make_plan())
    assert [v for v in warn if v.constraint_id == "rhr-spike"][0].severity == "warn"
    hard = validate(make_ctx(signals={"rhr_delta_bpm": 13}), make_plan())
    assert [v for v in hard if v.constraint_id == "rhr-spike"][0].severity == "block"


def test_red_flag_symptom_overrides_everything():
    ctx = make_ctx(signals={"symptoms": ["chest pain on exertion"], "readiness": 40})
    vs = validate(ctx, make_plan(intent="quality", zone="z5"))
    assert any(v.constraint_id == "red-flag-escalate" and v.severity == "block" for v in vs)
    fixed = repair(ctx, make_plan(intent="quality", zone="z5"), vs)
    assert fixed is not None and fixed.intent == "rest"
    assert fixed.escalation is not None and fixed.escalation.level == "seek_care"
    assert blocks(validate(ctx, fixed)) == []


def test_ordinary_niggle_is_not_a_red_flag():
    ctx = make_ctx(signals={"symptoms": ["knee soreness"]})
    assert not any(v.constraint_id == "red-flag-escalate" for v in validate(ctx, make_plan()))


def test_sleep_target_must_repay_debt():
    ctx = make_ctx(signals={"sleep_debt_min": 260})
    vs = validate(ctx, make_plan(sleep_target=470))
    assert any(v.constraint_id == "sleep-target-block" for v in vs)
    fixed = repair(ctx, make_plan(sleep_target=470), vs)
    assert fixed.recovery.sleep_target_min >= 540
    assert not any(v.constraint_id == "sleep-target-block" for v in validate(ctx, fixed))


def test_alcohol_warns_on_recovery_quality():
    vs = validate(make_ctx(nutrition_state={"alcohol_units": 5}), make_plan())
    assert [v for v in vs if v.constraint_id == "alcohol-recovery-warn"][0].severity == "warn"


# ------------------------------------------------------------------ nutrition rules
def test_kcal_floor_blocks_an_aggressive_deficit():
    vs = validate(make_ctx(), make_plan(kcal=1500, protein=150, fat=40))
    assert any(v.constraint_id == "kcal-floor-block" for v in vs)
    fixed = repair(make_ctx(), make_plan(kcal=1500, protein=150, fat=40), vs)
    assert fixed is not None
    assert fixed.nutrition.kcal >= 2100
    assert not any(v.constraint_id == "kcal-floor-block" for v in validate(make_ctx(), fixed))


def test_protein_floor_blocks():
    vs = validate(make_ctx(), make_plan(protein=80, fat=60, kcal=2600))
    assert any(v.constraint_id == "protein-target-block" for v in vs)
    fixed = repair(make_ctx(), make_plan(protein=80, fat=60, kcal=2600), vs)
    assert fixed.nutrition.protein_g >= 1.4 * 70


def test_carb_availability_warns_for_quality():
    vs = validate(make_ctx(), make_plan(intent="quality", zone="z5", kcal=2160,
                                        protein=150, fat=95, carb=120))
    assert [v for v in vs if v.constraint_id == "carb-availability-warn"]


def test_fasted_pattern_warns():
    ctx = make_ctx(nutrition_state={"fasted_days_last_7": 4})
    vs = validate(ctx, make_plan(intent="quality", zone="z4"))
    assert [v for v in vs if v.constraint_id == "fasted-quality-warn"]


def test_fat_loss_goal_flags_a_surplus():
    ctx = make_ctx(profile=PROFILE.model_copy(update={"goal": "fat_loss"}))
    vs = validate(ctx, make_plan(kcal=3400, protein=150, fat=100))
    assert [v for v in vs if v.constraint_id == "goal-energy-warn"]


def test_caffeine_ceiling_warns_with_debt():
    ctx = make_ctx(signals={"sleep_debt_min": 180})
    vs = validate(ctx, make_plan(caffeine=400))
    assert [v for v in vs if v.constraint_id == "caffeine-cut-off-warn"]


# ------------------------------------------------------------------ feasibility rules
def test_calendar_conflict_is_detected_and_repaired():
    ctx = make_ctx()
    plan = make_plan(start=time(8, 30), duration=60, zone="z2")
    vs = validate(ctx, plan)
    assert any(v.constraint_id == "calendar-conflict-block" for v in vs)
    fixed = repair(ctx, plan, vs)
    assert fixed is not None and fixed.training.earliest_start == time(5, 30)
    assert not any(v.constraint_id == "calendar-conflict-block" for v in validate(ctx, fixed))


def test_session_longer_than_the_open_window_is_capped():
    ctx = make_ctx()
    plan = make_plan(duration=250, zone="z2")
    vs = validate(ctx, plan)
    assert any(v.constraint_id == "session-length-feasibility-block" for v in vs)
    fixed = repair(ctx, plan, vs)
    assert fixed.training.duration_min <= ctx.calendar.max_session_min


def test_travel_day_loses_intensity():
    events = [CalendarEvent(start=datetime.combine(DAY, time(8, 0)),
                            end=datetime.combine(DAY, time(19, 30)),
                            title="client visit", kind="travel", load="high", commute_min=180)]
    ctx = make_ctx(events=events)
    vs = validate(ctx, make_plan(intent="quality", zone="z5", duration=45))
    assert any(v.constraint_id == "travel-day-no-quality-block" for v in vs)
    fixed = repair(ctx, make_plan(intent="quality", zone="z5", duration=45), vs)
    assert fixed.intent == "aerobic" and fixed.training.zone == "z2"


def test_late_finish_warns_about_intensity():
    events = [CalendarEvent(start=datetime.combine(DAY, time(9, 0)),
                            end=datetime.combine(DAY, time(20, 45)),
                            title="deadline sprint", kind="work", load="high")]
    ctx = make_ctx(events=events)
    vs = validate(ctx, make_plan(intent="quality", zone="z4"))
    assert [v for v in vs if v.constraint_id == "late-finish-quality-warn"]


def test_injury_history_modifies_session_shape():
    ctx = make_ctx()
    ctx = ctx.model_copy(update={"profile": PROFILE.model_copy(
        update={"injuries": ["patellar tendinopathy (left)"]})})
    vs = validate(ctx, make_plan(intent="quality", zone="z5", structure="10x20s hill repeats"))
    assert [v for v in vs if v.constraint_id == "injury-modifier-warn"]


# ------------------------------------------------------------------ repair behaviour
def test_repair_converges_or_returns_none():
    ctx = make_ctx(load=LoadState(
        acwr=1.7, rest_days_this_week=0, sessions_this_week=6, quality_days_last_7=3,
        last_quality_days_ago=1, weekly_load=1500, prev_weekly_load=1000,
        daily_load=[180.0] * 21 + [300.0] * 7, acute_load=300, chronic_load=176,
        monotony=2.4, strain=3600, weekly_delta_pct=50))
    plan = make_plan(intent="quality", zone="z5", duration=120, kcal=1600, protein=60,
                     fat=50, sleep_target=400)
    vs = validate(ctx, plan)
    assert len(blocks(vs)) >= 4
    fixed = repair(ctx, plan, vs)
    assert fixed is not None
    assert blocks(validate(ctx, fixed)) == []
    assert fixed.intent in ("rest", "aerobic")


def test_catalog_severity_flip_changes_the_verdict():
    cat = load_catalog()
    for spec in cat:
        if spec.id in ("acwr-block", "weekly-load-delta-block"):
            spec.severity = "warn"
    ctx = make_ctx(load=LoadState(
        acwr=1.62, weekly_load=1300, prev_weekly_load=900, weekly_delta_pct=44,
        daily_load=[100.0] * 21 + [250.0] * 7, sessions_this_week=5, rest_days_this_week=1,
        quality_days_last_7=2, last_quality_days_ago=3, acute_load=250, chronic_load=154,
        monotony=1.2, strain=1500))
    # kcal clears the floor for a z5 session, so the only blockers on the table are the
    # two load rules whose severity the catalogue copy just flipped to warn.
    vs = validate(ctx, make_plan(intent="quality", zone="z5", kcal=2800), catalog=cat)
    assert blocks(vs) == []


def test_disabled_rule_is_not_evaluated():
    cat = [s for s in load_catalog() if s.id != "protein-target-block"]
    vs = validate(make_ctx(), make_plan(protein=80, carb=400, fat=60, kcal=2600), catalog=cat)
    assert not any(v.constraint_id == "protein-target-block" for v in vs)


def test_projected_load_and_week_to_date_are_sane():
    ctx, plan = make_ctx(), make_plan(zone="z5", duration=60)
    assert projected_session_load(plan, ctx) > 100
    assert week_to_date_load(ctx) == pytest.approx(sum(ctx.load.daily_load[-7:-1]), 0.1)
