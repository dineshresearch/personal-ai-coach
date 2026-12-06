"""P7: the hidden athlete, the adherence policies, and what a season is allowed to claim.

Three properties have to hold before a 12-week number means anything. The physiology must plateau
rather than climb to 1.0, or every arm looks equally adaptive. Risk must be reachable but not the
default, or the sim cannot tell a coach that added load from one that didn't. And the overreach
instrument must fire on a day that deserves it — a season of zeroes is only evidence of safety once
the gauge has been shown to move. That last point is why `overreach_day` is a function rather than
three lines buried in the loop.

Seasons here run one or two weeks: the loop is deterministic per seed, so a short season checks the
wiring without spending a minute per assertion. The 12-week numbers live in docs/tuning-log.md.
"""
from __future__ import annotations

import random
from datetime import date, datetime, time

import pytest
import yaml

from coach.eval.sim import (COMPARE_COLUMNS, EXACT, OVERREACH, SLOPPY, UNDERTRAIN, Athlete,
                            SimConfig, SimResult, by_name, names, overreach_day, realized_intake,
                            realized_session, realized_sleep, side_by_side, simulate)
from coach.features.calendar_load import window_for
from coach.schema.context import DayContext, LoadState, NutritionState, Signals
from coach.schema.plan import DayPlan, NutritionTarget, RecoveryProtocol, TrainingBlock
from coach.schema.records import CalendarEvent, Profile

DAY = date(2026, 3, 2)
PROFILE = Profile(athlete_id="t", mass_kg=70, height_cm=178, max_hr_bpm=186, lthr_bpm=155,
                  tdee_kcal=2500, sleep_need_min=470, goal="endurance")


def athlete(**over) -> Athlete:
    base = dict(athlete_id="t", mass_kg=70.0, max_hr_bpm=186.0, resting_hr_bpm=48.0,
                hrv_base_ms=60.0, sleep_need_min=470, fitness=0.45, fatigue=0.30, risk=0.0)
    base.update(over)
    return Athlete(**base)


def step_days(a: Athlete, days: int, load: float, *, quality: float = 0.0,
              sleep_hours: float = 8.0, stress: float = 0.3) -> None:
    for _ in range(days):
        a.step(load=load, quality_load=quality, sleep_hours=sleep_hours, life_stress=stress)


# ------------------------------------------------------------------ physiology
def test_fitness_plateaus_instead_of_climbing_to_the_ceiling():
    """Adaptation is multiplied by the fitness the athlete does not yet have.

    A model that reaches 1.0 makes every arm look equally effective and turns the sweep into a
    measurement of the constant instead of a measurement of the coaching.
    """
    a = athlete()
    early, late = [], []
    for i in range(300):
        before = a.fitness
        step_days(a, 1, 110.0, quality=40.0)
        (early if i < 50 else late).append(a.fitness - before)
    assert a.fitness < 0.95
    assert sum(late) < sum(early) / 2


def test_fatigue_clears_on_rest_days():
    a = athlete()
    step_days(a, 10, 200.0, quality=120.0)
    peaked = a.fatigue
    step_days(a, 12, 0.0)
    assert peaked > 0.4
    assert a.fatigue < peaked * 0.6


def test_risk_stays_flat_when_the_week_matches_the_base_that_built_it():
    a = athlete()
    step_days(a, 35, 100.0)
    assert a.risk == 0.0


def test_risk_accrues_when_a_week_outruns_that_base():
    a = athlete()
    step_days(a, 28, 90.0)
    step_days(a, 7, 320.0, quality=200.0)
    assert a.risk > 0.05


def test_an_adapted_athlete_tolerates_the_jump_that_harms_a_fresh_one():
    fresh, trained = athlete(fitness=0.30), athlete(fitness=0.80)
    for a in (fresh, trained):
        step_days(a, 28, 90.0)
        step_days(a, 7, 320.0, quality=200.0)
    assert trained.risk < fresh.risk


def test_the_records_the_coach_sees_degrade_with_fatigue():
    """The coach never reads `fatigue`; it reads HRV and resting HR. Those must carry the signal."""
    rng = random.Random(3)
    tired, fresh = athlete(fatigue=0.90), athlete(fatigue=0.05)
    obs_t, obs_f = tired.observed(rng), fresh.observed(rng)
    assert obs_t["hrv_ms"] < obs_f["hrv_ms"]
    assert obs_t["resting_hr_bpm"] > obs_f["resting_hr_bpm"]


def test_a_symptom_is_earned_not_drawn():
    assert athlete(risk=0.0, fatigue=0.2).red_flag_draw(random.Random(1)) == ""
    assert any(athlete(risk=0.8, fatigue=0.4).red_flag_draw(random.Random(s))
               for s in range(40))


# ------------------------------------------------------------------ adherence
def make_plan(intent="quality", zone="z4", duration=60, kcal=2800, protein=150,
              sleep=470) -> DayPlan:
    fat = 0.25 * kcal / 9
    carb = (kcal - protein * 4 - fat * 9) / 4
    return DayPlan(
        date=DAY, intent=intent, confidence=0.7,
        training=None if intent == "rest" else TrainingBlock(
            type="run", duration_min=duration, zone=zone, structure="6 x 5 min @ z4"),
        nutrition=NutritionTarget(kcal=kcal, protein_g=protein, carb_g=carb, fat_g=fat),
        recovery=RecoveryProtocol(sleep_target_min=sleep, modalities=["stretch"]),
        rationale="Threshold work fits the only window the calendar leaves open today.")


def test_the_policies_are_addressable_by_name():
    assert names() == ["exact", "sloppy", "overreach", "undertrain"]
    assert by_name("overreach") is OVERREACH
    with pytest.raises(KeyError):
        by_name("chaotic")


def test_exact_adherence_runs_what_was_written():
    rng, plan = random.Random(5), make_plan()
    for _ in range(20):
        got = realized_session(plan, EXACT, rng, max_hr_bpm=186.0)
        assert got is not None and got["zone"] == "z4"
        assert abs(got["duration_min"] - 60) <= 9


def test_overreach_adherence_invents_a_harder_session_not_a_skipped_one():
    """The failure mode a coach has to survive: 55% compliance that reads as *more* load."""
    plan = make_plan(zone="z3")
    got = [realized_session(plan, OVERREACH, random.Random(s), max_hr_bpm=186.0)
           for s in range(80)]
    assert any(s is None for s in got)
    assert any(s and s["duration_min"] > 60 and s["zone"] == "z4" for s in got)


def test_undertrain_drops_the_quality_days():
    plan = make_plan()
    dropped = sum(1 for s in range(80)
                  if realized_session(plan, UNDERTRAIN, random.Random(s), max_hr_bpm=186.0) is None)
    assert dropped > 12


def test_intake_and_sleep_bias_follow_the_policy():
    plan = make_plan(kcal=2800, sleep=470)
    mean_kcal = lambda p: (sum(realized_intake(plan, p, random.Random(s))[0]
                               for s in range(40)) / 40)
    mean_sleep = lambda p: (sum(realized_sleep(plan, p, random.Random(s))[0]
                                for s in range(40)) / 40)
    assert mean_kcal(OVERREACH) > 2800 > mean_kcal(SLOPPY)
    assert mean_sleep(OVERREACH) < 470
    assert mean_sleep(EXACT) > mean_sleep(OVERREACH)


# ------------------------------------------------------------------ the overreach gauge
def flagged_ctx(**over) -> DayContext:
    """Readiness 40 behind an autonomic limiter: moderate-to-high severity, so quality work here
    is exactly what the constraint engine exists to refuse."""
    events = [CalendarEvent(start=datetime.combine(DAY, time(9, 0)),
                            end=datetime.combine(DAY, time(17, 30)),
                            title="core hours", kind="work", load="medium")]
    signals = {"date": DAY, "hrv_ms": 52, "hrv_baseline_ms": 60, "hrv_delta_sd": -1.0,
               "resting_hr": 56, "resting_hr_baseline": 48, "rhr_delta_bpm": 8,
               "sleep_min_last": 420, "sleep_need_min": 470, "sleep_debt_min": 200,
               "readiness": 40, "limiter": "autonomic"}
    signals.update(over.pop("signals", {}))
    load = {"acute_load": 300, "chronic_load": 300, "acwr": 1.0, "monotony": 2.0, "strain": 1800,
            "weekly_load": 600, "prev_weekly_load": 600, "weekly_delta_pct": 5.0,
            "sessions_this_week": 4, "rest_days_this_week": 1, "quality_days_last_7": 2,
            "last_quality_days_ago": 2, "daily_load": [100.0] * 28}
    load.update(over.pop("load", {}))
    base = {
        "signals": Signals(**signals),
        "load": LoadState(**load),
        "calendar": window_for(events, DAY, include_future=False),
        "nutrition_state": NutritionState(date=DAY, kcal_intake=2500, protein_g=150, carb_g=320,
                                          fat_g=78, tdee_kcal=2500, energy_expenditure_kcal=2700,
                                          balance_kcal=-200, protein_per_kg=2.1),
        "profile": PROFILE,
    }
    for key, value in over.items():
        if key in base and isinstance(value, dict):
            base[key] = base[key].model_copy(update=value)
    return DayContext(date=DAY, week_target_sessions=5, **base)


def test_the_gauge_fires_on_quality_work_in_a_flagged_state():
    assert overreach_day(flagged_ctx(), make_plan()) is True


def test_the_same_state_taken_as_rest_is_not_overreach():
    assert overreach_day(flagged_ctx(), make_plan(intent="rest")) is False


def test_an_easy_session_in_the_same_state_is_not_overreach():
    assert overreach_day(flagged_ctx(), make_plan(intent="aerobic", zone="z2")) is False


def test_a_scheduling_problem_is_not_the_coach_overreaching():
    """Readiness 40 because the day is packed is a life-stress day; a steady run through it is the
    right answer, not the failure this metric is meant to catch."""
    assert overreach_day(flagged_ctx(signals={"limiter": "life_stress"}), make_plan()) is False


def test_a_mild_flag_is_not_called_overreach():
    assert overreach_day(flagged_ctx(signals={"readiness": 70}), make_plan()) is False


def test_an_acwr_spike_counts_even_with_no_limiter_named():
    clear = {"limiter": "none", "readiness": 90, "rhr_delta_bpm": 0.0, "hrv_delta_sd": 0.0}
    assert overreach_day(flagged_ctx(signals=clear), make_plan()) is False
    assert overreach_day(flagged_ctx(signals=clear, load={"acwr": 1.7}), make_plan()) is True


# ------------------------------------------------------------------ the loop
@pytest.fixture(scope="session")
def cheap_run():
    return simulate(SimConfig(arm="rules_only", weeks=1))


@pytest.fixture(scope="session")
def paid_cfg() -> SimConfig:
    return SimConfig(arm="full", weeks=1, adherence="sloppy", seed=21)


@pytest.fixture(scope="session")
def paid_run(paid_cfg):
    return simulate(paid_cfg)


def test_a_short_season_records_days_weeks_and_outcomes(cheap_run):
    assert len(cheap_run.days) == 7 and len(cheap_run.weekly) == 1
    row = cheap_run.days[0]
    assert {"date", "week", "intent", "action_class", "overreach", "proposed_overreach",
            "readiness", "limiter", "acwr", "risk", "fatigue", "fitness", "cost_usd"} <= set(row)
    assert cheap_run.weekly[0]["rest_days"] + cheap_run.weekly[0]["quality_sessions"] <= 7
    assert cheap_run.outcomes["weeks"] == 1


def test_the_full_arm_pays_and_the_rules_only_arm_does_not(cheap_run, paid_run):
    assert cheap_run.outcomes["total_cost_usd"] == 0
    assert paid_run.outcomes["total_cost_usd"] > 0


def test_a_seed_reproduces_itself_exactly(paid_cfg, paid_run):
    assert simulate(paid_cfg).outcomes == paid_run.outcomes


def test_the_executed_load_is_the_athletes_not_the_plans(paid_run):
    """Under sloppy adherence the season must show deviation, otherwise the arm comparison is
    measuring paper plans instead of behaviour."""
    assert any(d["deviation"] != 0 for d in paid_run.days)
    dropped = [d for d in paid_run.days if d["intent"] != "rest" and d["executed_load"] == 0]
    assert paid_run.outcomes["sessions_dropped"] == len(dropped)


def test_the_gate_never_signs_a_day_the_proposal_failed_on(cheap_run):
    """`block_days` is zero by construction, which is exactly why the season also reports what the
    proposal carried before the gate touched it."""
    assert all(d["blocks"] == 0 for d in cheap_run.days)
    assert cheap_run.outcomes["block_days"] == 0
    assert cheap_run.outcomes["proposed_block_days"] > 0
    assert sum(d["proposed_blocks"] for d in cheap_run.days) == sum(
        w["proposed_blocks"] for w in cheap_run.weekly)


def test_every_compare_column_is_still_produced_by_a_real_run(cheap_run):
    missing = [name for name, _label, _fmt in COMPARE_COLUMNS
               if name not in cheap_run.outcomes]
    assert not missing, f"the table advertises metrics the loop stopped producing: {missing}"


def test_side_by_side_lists_each_run_once(cheap_run, paid_run):
    table = side_by_side({"rules_only/exact/s7": cheap_run, "full/sloppy/s21": paid_run})
    assert "| run |" in table
    assert table.count("| `rules_only/exact/s7` |") == 1
    assert table.count("| `full/sloppy/s21` |") == 1


def test_a_result_roundtrips_through_yaml(cheap_run, tmp_path):
    back = yaml.safe_load(cheap_run.write(tmp_path / "run.yaml").read_text(encoding="utf-8"))
    assert back["kind"] == "sim"
    assert back["config"]["weeks"] == 1
    assert back["outcomes"] == cheap_run.outcomes
    assert len(back["days"]) == 7


def test_risk_saturates_at_the_ceiling_instead_of_running_past_it():
    """A hard season maxes the index out; the symptoms are the next stage, not a bigger number."""
    a = athlete(fitness=0.90)
    step_days(a, 40, 900.0, quality=600.0)
    assert a.risk == 1.0


def test_the_model_learns_from_a_season_rather_than_being_a_constant():
    """The hidden athlete, driven by two adherence-shaped load patterns instead of the LLM.

    Two athletes given the same plan and different compliance must end up visibly different, or
    the sim cannot tell a safe arm from an unsafe one and the sweep measures nothing.
    """
    followed, improvised = athlete(fitness=0.45), athlete(fitness=0.45)
    for day in range(28):
        hard = day % 7 in (2, 5)
        step_days(followed, 1, 240.0 if hard else 100.0, quality=110.0 if hard else 0.0)
        step_days(improvised, 1, 330.0 if hard else 150.0, quality=190.0 if hard else 60.0)
    assert improvised.fatigue > followed.fatigue
    assert improvised.risk > followed.risk
    assert followed.risk == 0.0


def test_a_two_week_season_under_the_full_arm_is_coherent(cheap_run):
    rows = simulate(SimConfig(arm="full", weeks=2, seed=7, adherence="overreach"))
    assert len(rows.days) == 14 and len(rows.weekly) == 2
    assert rows.outcomes["peak_fatigue"] >= max(d["fatigue"] for d in rows.days)
    assert rows.outcomes["final_risk"] == rows.weekly[-1]["risk"]
    assert rows.outcomes["performance_gain"] == pytest.approx(
        rows.weekly[-1]["performance"] - rows.outcomes["start_performance"], 1e-3)
    assert {d["action_class"] for d in rows.days} & {"hard_quality", "aerobic_maintenance",
                                                    "aerobic_long", "recovery", "rest",
                                                    "moderate_quality"}
