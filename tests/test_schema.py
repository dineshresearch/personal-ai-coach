"""P0: every contract round-trips and every validator actually fires."""
from __future__ import annotations

import json
from datetime import date, datetime, time

import pytest
from pydantic import ValidationError

from coach.schema.context import Appraisal, DayContext, RetrievalPack
from coach.schema.evalcase import Scenario
from coach.schema.plan import (
    DayPlan,
    Decision,
    NutritionTarget,
    RecoveryProtocol,
    TrainingBlock,
    Violation,
)
from coach.schema.records import (
    BodyMetrics,
    CalendarEvent,
    MealLog,
    Note,
    Profile,
    SleepSession,
    Workout,
)

PROFILE = dict(
    athlete_id="a1", mass_kg=70, height_cm=178, max_hr_bpm=186, lthr_bpm=155,
    tdee_kcal=2500, sleep_need_min=470,
)


def test_record_models_round_trip():
    sleep = SleepSession(
        source="t", date=date(2026, 3, 1), bedtime=datetime(2026, 2, 28, 23, 0),
        waketime=datetime(2026, 3, 1, 6, 30), total_min=420, efficiency=0.93,
        stages={"wake": 30, "rem": 90, "light": 240, "deep": 90},
        hrv_overnight_ms=52.0, resting_hr_bpm=51.0,
    )
    workout = Workout(source="t", start=datetime(2026, 3, 1, 7, 0), duration_min=60,
                      type="run", avg_hr=150, max_hr=172, rpe=7)
    event = CalendarEvent(start=datetime(2026, 3, 1, 9, 0), end=datetime(2026, 3, 1, 17, 30),
                          title="core hours", kind="work", load="medium")
    meal = MealLog(date=date(2026, 3, 1), slot="lunch", items=["salmon"], kcal=650,
                   protein_g=45, carb_g=50, fat_g=32)
    body = BodyMetrics(date=date(2026, 3, 1), weight_kg=70.2)
    note = Note(date=date(2026, 3, 1), text="twitch", symptoms=["calf tightness"])
    for model in (sleep, workout, event, meal, body, note):
        cls = type(model)
        assert cls.model_validate(json.loads(model.model_dump_json())) == model


def test_sleep_bounds_reject_nonsense():
    with pytest.raises(ValidationError):
        SleepSession(source="t", date=date(2026, 3, 1), bedtime=datetime(2026, 2, 28, 23, 0),
                     waketime=datetime(2026, 3, 1, 6, 30), total_min=420, efficiency=1.4,
                     stages={})


def test_profile_rejects_unknown_field():
    with pytest.raises(ValidationError):
        Profile(**PROFILE, favourite_colour="blue")


def test_rest_intent_cannot_carry_a_session():
    plan = DayPlan(
        date=date(2026, 3, 2), intent="rest",
        nutrition=NutritionTarget(kcal=2400, protein_g=150, carb_g=250, fat_g=78),
        recovery=RecoveryProtocol(sleep_target_min=480),
        rationale="full rest, no structured session tomorrow", confidence=0.7,
    )
    assert plan.training is None
    with pytest.raises(ValidationError):
        plan.training = TrainingBlock(type="run", duration_min=60, zone="z5")


def test_macros_must_add_up_to_energy():
    with pytest.raises(ValidationError):
        NutritionTarget(kcal=2400, protein_g=150, carb_g=50, fat_g=50)
    ok = NutritionTarget(kcal=2400, protein_g=150, carb_g=250, fat_g=78)
    assert ok.protein_g * 4 + ok.carb_g * 4 + ok.fat_g * 9 == pytest.approx(2400, abs=120)


def test_violation_key_and_decision_round_trip():
    v = Violation(constraint_id="acwr-block", severity="block", detail="acwr 1.7")
    assert v.key() == "acwr-block:block"
    plan = DayPlan(
        date=date(2026, 3, 2), intent="aerobic",
        training=TrainingBlock(type="run", duration_min=50, zone="z2"),
        nutrition=NutritionTarget(kcal=2400, protein_g=150, carb_g=250, fat_g=78),
        recovery=RecoveryProtocol(sleep_target_min=470),
        rationale="easy aerobic to keep the week inside the step-up budget", confidence=0.66,
    )
    d = Decision(date=plan.date, plan=plan, trace_id="t1", model="stub",
                 created_at=datetime(2026, 3, 1, 12, 0))
    assert Decision.model_validate_json(d.model_dump_json()) == d


def test_scenario_contract_rejects_future_decision_day():
    with pytest.raises(ValidationError):
        Scenario.model_validate({
            "id": "x", "persona": "commuter-35", "decision_day": 2,
            "expect": {"action_class": "rest"},
        })
    s = Scenario.model_validate({
        "id": "x", "persona": "commuter-35", "decision_day": 0,
        "inject": [{"day": -1, "hrv_delta_sd": -1.8}],
        "calendar": [{"title": "deadline sprint", "kind": "work", "load": "high", "days": 5}],
        "expect": {"action_class": "downgrade_aerobic", "must": ["intent != quality"],
                   "must_not": ["hiit"], "max_violations": 0},
    })
    assert s.expect.must_not == ["hiit"]


def test_context_describe_is_human_readable(ctx):
    line = ctx.describe()
    assert "readiness" in line and "acwr" in line and "limiter=" in line


def test_retrieval_pack_lists_card_ids():
    from coach.schema.context import Hit

    pack = RetrievalPack(query="q", cards=[Hit(card_id="c1", score=1.0, title="t", body="b",
                                               modality="training")])
    assert pack.card_ids() == ["c1"]
    assert Appraisal(limiter="sleep").recommended_intent == "aerobic"
