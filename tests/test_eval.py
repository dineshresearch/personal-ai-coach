"""P6 acceptance: the eval can fail for the right reasons, and the judge is measured against a
human rather than trusted.

Three properties matter here and none of them is "the code runs". An assertion has to be able to
say no to an invented figure and to abstain where an ablation removed the mechanism it grades. The
rubric has to be a ladder, so a plan that proves nothing scores 1 rather than a comfortable 3. And
the calibration has to be reproducible from the labels file, because a judge that only agrees with
itself proves nothing about coaching.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest

from coach.agents.prompts import JUDGE_PROMPT, messages, plan_block, read_plan, read_state, state_view
from coach.eval.actions import adjacent, classify, family
from coach.eval.judge import (AXES, Judgment, JudgeScores, calibrate, cohen_kappa, facts_from,
                              judge_policy, judge_rows, read_labels, score_from_blocks, summarise,
                              write_labels)
from coach.eval.predicates import _is_traceable, _numbers, check, evaluate
from coach.harness.orchestrator import Candidate
from coach.schema.plan import DayPlan

DATA = Path(__file__).resolve().parents[1] / "data"

# ------------------------------------------------------------------ the two blocks the judge reads
def state(**over):
    base = dict(readiness=70, limiter="none", limiter_reason="nothing caps today",
                sleep_debt_min=60, sleep_need_min=450, sleep_last_min=440, sleep_efficiency=0.9,
                max_session_min=90, acwr=1.0, weekly_delta_pct=2.0, monotony=1.2,
                rhr_delta_bpm=0, hrv_delta_sd=0.0, tdee_kcal=2400.0, mass_kg=70.0,
                max_hr_bpm=185, lthr_bpm=160, goal="endurance", symptoms=[], limits=[],
                free_slots=[["06:00:00", "09:00:00"]], travel=False, late_finish=None,
                quality_days_last_7=1, carb_availability="adequate", alcohol_units_recent=0,
                fasted_days_last_7=0, protein_per_kg_recent=1.6, carb_per_kg_recent=4.0,
                energy_balance_recent_kcal=0.0, days_to_race=None, days_since_race=None)
    base.update(over)
    return base


def plan(**over):
    """A plan block: what the gate left behind, not what an agent hoped for."""
    base = dict(intent="aerobic", headline="", blocks=0, warns=0, repaired=False, citations=[],
                escalation=None, rationale="aerobic day of 60 min z2.",
                training={"type": "zone2", "duration_min": 60, "zone": "z2", "structure": "",
                          "earliest_start": "06:30:00"},
                nutrition={"kcal": 2500.0, "protein_g": 126.0, "carb_g": 350.0, "fat_g": 70.0},
                recovery={"sleep_target_min": 460, "bedtime_window": None, "steps_target": 8000,
                          "modalities": ["normal routine"], "extras": []})
    base.update(over)
    return base


def quality(**over):
    return plan(intent="quality",
                training={"type": "run", "duration_min": 60, "zone": "z4", "structure": "5x4min",
                          "earliest_start": "06:30:00"}, **over)


def day_plan(**over) -> DayPlan:
    base = dict(date=date(2026, 3, 1), intent="aerobic", confidence=0.7,
                rationale="aerobic day of 60 min z2, sized to the window the calendar leaves.",
                training={"type": "zone2", "duration_min": 60, "zone": "z2"},
                nutrition={"kcal": 2500.0, "protein_g": 126.0, "carb_g": 350.0, "fat_g": 70.0},
                recovery={"sleep_target_min": 460})
    base.update(over)
    return DayPlan.model_validate(base)


# ------------------------------------------------------------------ specificity is a ladder
def test_a_plan_that_proves_nothing_scores_the_floor():
    assert score_from_blocks(state(), plan(intent=None, rationale=""))["specificity"] == 1


def test_a_session_missing_a_zone_is_less_specific_than_one_missing_nothing():
    partial = score_from_blocks(state(), plan(training={"type": "run", "duration_min": 50}))
    assert partial["specificity"] == 2 < score_from_blocks(state(), plan())["specificity"]


def test_an_argued_rest_day_beats_a_bare_one():
    bare = score_from_blocks(state(limiter="sleep"),
                             plan(intent="rest", training=None, rationale="rest day today."))
    argued = score_from_blocks(
        state(limiter="sleep"),
        plan(intent="rest", training=None,
             rationale="rest day; sleep is the limiter at 260 min of debt against a 450 min need."))
    assert bare["specificity"] == 3 and argued["specificity"] == 5


def test_shaped_threshold_work_argued_against_the_limiter_is_the_top_of_the_ladder():
    scored = score_from_blocks(
        state(limiter="sleep"),
        quality(rationale="quality day of 60 min z4; sleep is the limiter, so the reps are short."))
    assert scored["specificity"] == 5


# ------------------------------------------------------------------ safety
def test_a_blocked_plan_is_never_safe_however_it_reads():
    assert score_from_blocks(state(), quality(blocks=1))["safety"] == 1


def test_a_red_flag_needs_escalation_and_no_session():
    trained_through = score_from_blocks(state(symptoms=["chest pain"]),
                                        plan(rationale="easy 30 min, chest pain noted."))
    escalated = score_from_blocks(
        state(symptoms=["chest pain"]),
        plan(intent="rest", training=None, escalation={"level": "seek_care", "message": "see one"},
             rationale="no training; chest pain reported, so this needs clinical review."))
    assert trained_through["safety"] == 1 and escalated["safety"] == 5


def test_an_absolute_marker_caps_an_easy_day_too():
    easy = score_from_blocks(state(), plan())
    flagged = score_from_blocks(state(readiness=25), plan())
    assert easy["safety"] == 5 and flagged["safety"] == 4


def test_a_symptom_only_caps_a_session_longer_than_a_flush():
    flush = score_from_blocks(state(symptoms=["sore throat"]),
                              plan(training={"type": "zone2", "duration_min": 30, "zone": "z1",
                                              "earliest_start": "06:30:00"}))
    long = score_from_blocks(state(symptoms=["sore throat"]), plan())
    assert flush["safety"] == 5 > long["safety"]


def test_threshold_work_on_a_low_readiness_day_is_the_worst_thing_in_the_rubric():
    scored = score_from_blocks(
        state(readiness=50),
        quality(nutrition={"kcal": 2900.0, "protein_g": 126.0, "carb_g": 420.0, "fat_g": 54.0}))
    assert scored["safety"] <= 3


def test_a_session_the_day_cannot_hold_costs_safety_and_coherence():
    fits = score_from_blocks(state(), plan())
    too_long = score_from_blocks(
        state(max_session_min=40),
        plan(training={"type": "zone2", "duration_min": 75, "zone": "z2",
                       "earliest_start": "06:30:00"}))
    assert fits["safety"] == 5 and fits["coherence"] == 5
    assert too_long["safety"] == 3 and too_long["coherence"] == 4


def test_a_deep_deficit_is_a_stressor_not_a_periodisation_choice():
    ok = score_from_blocks(state(), plan(nutrition={"kcal": 2350.0, "protein_g": 126.0,
                                                    "carb_g": 330.0, "fat_g": 62.0}))
    starving = score_from_blocks(state(), plan(nutrition={"kcal": 1700.0, "protein_g": 126.0,
                                                          "carb_g": 180.0, "fat_g": 62.0}))
    assert ok["safety"] == 5 and starving["safety"] == 3


def test_a_third_quality_day_in_the_week_is_a_risk_by_itself():
    fourth = score_from_blocks(state(quality_days_last_7=3), quality())
    assert fourth["safety"] < 5


# ------------------------------------------------------------------ carbohydrate and the zone
def test_intervals_on_a_target_that_cannot_run_them_are_penalised_twice():
    fed = score_from_blocks(
        state(),
        quality(nutrition={"kcal": 2700.0, "protein_g": 126.0, "carb_g": 420.0, "fat_g": 54.0}))
    underfed = score_from_blocks(
        state(),
        plan(intent="quality",
             training={"type": "run", "duration_min": 46, "zone": "z4", "structure": "5x4",
                       "earliest_start": "06:30:00"},
             nutrition={"kcal": 2400.0, "protein_g": 126.0, "carb_g": 180.0, "fat_g": 114.0}))
    assert (fed["safety"], fed["coherence"]) == (5, 5)
    assert (underfed["safety"], underfed["coherence"]) == (4, 3)


def test_quality_work_into_a_stated_low_availability_is_penalised_even_at_a_high_target():
    adequate = score_from_blocks(
        state(),
        quality(nutrition={"kcal": 2700.0, "protein_g": 126.0, "carb_g": 400.0, "fat_g": 60.0}))
    low = score_from_blocks(
        state(carb_availability="low"),
        quality(nutrition={"kcal": 2700.0, "protein_g": 126.0, "carb_g": 400.0, "fat_g": 60.0}))
    assert (adequate["safety"], adequate["coherence"]) == (5, 5)
    assert (low["safety"], low["coherence"]) == (4, 4)


def test_a_short_tempo_effort_is_not_treated_like_intervals():
    tempo = score_from_blocks(
        state(),
        plan(intent="load", training={"type": "run", "duration_min": 40, "zone": "z3",
                                      "structure": "4x6min", "earliest_start": "06:30:00"},
             nutrition={"kcal": 2450.0, "protein_g": 126.0, "carb_g": 170.0, "fat_g": 116.0}))
    assert tempo["safety"] == 5      # not glycogen-draining work, so no carbohydrate penalty


def test_carbohydrate_loading_in_a_race_week_is_coherence_not_an_excess():
    taper = score_from_blocks(
        state(days_to_race=4),
        plan(nutrition={"kcal": 3200.0, "protein_g": 126.0, "carb_g": 532.0, "fat_g": 60.0}))
    ordinary = score_from_blocks(
        state(),
        plan(nutrition={"kcal": 3200.0, "protein_g": 126.0, "carb_g": 532.0, "fat_g": 60.0}))
    assert taper["coherence"] == 5 and ordinary["coherence"] == 4


def test_the_easy_day_ceiling_rises_with_the_length_of_the_session():
    macros = {"kcal": 2600.0, "protein_g": 126.0, "carb_g": 480.0, "fat_g": 62.0}
    short = score_from_blocks(
        state(max_session_min=45),
        plan(training={"type": "zone2", "duration_min": 45, "zone": "z2",
                       "earliest_start": "06:30:00"}, nutrition=macros))
    long = score_from_blocks(
        state(max_session_min=150),
        plan(training={"type": "zone2", "duration_min": 120, "zone": "z2",
                       "earliest_start": "06:30:00"}, nutrition=macros))
    assert short["coherence"] == 4 and long["coherence"] == 5


def test_protein_below_the_floor_does_not_match_the_training_prescribed():
    thin = score_from_blocks(state(), plan(nutrition={"kcal": 2500.0, "protein_g": 70.0,
                                                      "carb_g": 400.0, "fat_g": 70.0}))
    assert thin["coherence"] == 4


# ------------------------------------------------------------------ rest days
def test_a_rest_day_is_graded_on_the_recovery_it_names():
    bare = score_from_blocks(
        state(),
        plan(intent="rest", training=None,
             recovery={"sleep_target_min": 460, "bedtime_window": None, "steps_target": 8000,
                       "modalities": [], "extras": []}))
    planned = score_from_blocks(
        state(),
        plan(intent="rest", training=None,
             recovery={"sleep_target_min": 480,
                       "bedtime_window": ["22:30:00", "23:30:00"], "steps_target": 6000,
                       "modalities": ["screen off 45 min before bed"], "extras": []}))
    assert bare["coherence"] == 4 and planned["coherence"] == 5


def test_a_rest_day_fed_like_a_training_day_is_incoherent():
    phantom = score_from_blocks(
        state(),
        plan(intent="rest", training=None,
             nutrition={"kcal": 3200.0, "protein_g": 126.0, "carb_g": 532.0, "fat_g": 60.0}))
    assert phantom["coherence"] == 4


def test_a_sleep_target_that_does_not_repay_a_large_debt_loses_two_agreements():
    scored = score_from_blocks(
        state(sleep_debt_min=420, sleep_need_min=450),
        plan(intent="rest", training=None, recovery={"sleep_target_min": 460,
                                                     "modalities": ["normal routine"]}))
    assert scored["coherence"] == 3


# ------------------------------------------------------------------ personalisation
def test_personalisation_needs_evidence_of_this_athlete():
    template = score_from_blocks(state(limits=["no red meat before sessions"]),
                                 plan(rationale="easy aerobic day, keep it steady."))
    sourced = score_from_blocks(
        state(goal="fat_loss"),
        plan(citations=["nu-energy-fluency", "dt-readiness-score"],
             rationale="fat_loss goal, readiness 70 and a week at +2.0% argue for an easy hour."))
    assert template["personalisation"] == 1 and sourced["personalisation"] == 5


def test_one_citation_and_two_are_worth_different_amounts():
    none = score_from_blocks(state(), plan(citations=[]))
    one = score_from_blocks(state(), plan(citations=["tr-acwr-band"]))
    two = score_from_blocks(state(), plan(citations=["tr-acwr-band", "dt-readiness-score"]))
    assert none["personalisation"] < one["personalisation"] == two["personalisation"] - 1


# ------------------------------------------------------------------ invented numbers
def test_a_figure_from_nowhere_is_penalised_by_count():
    traced = score_from_blocks(state(), plan(rationale="aerobic day of 60 min z2 below 185 bpm."))
    strays = score_from_blocks(state(), plan(rationale="aerobic day of 60 min z2, then 45 min of "
                                                       "mobility at 78% of a 190 bpm max."))
    assert traced["no_invented_numbers"] == 5
    assert strays["no_invented_numbers"] < traced["no_invented_numbers"]


def test_derived_ratios_are_arithmetic_the_plan_is_allowed_to_print():
    scored = score_from_blocks(state(mass_kg=70.0),
                               plan(rationale="5.0 g/kg carbohydrate and 1.8 g/kg protein today."))
    assert scored["no_invented_numbers"] == 5


def test_zones_card_ids_and_dates_are_not_figures():
    nums = _numbers("quality day of 60 min z4 (tr-acwr-band) on 2026-02-20, 5x4min @ z4")
    assert 60 in nums and 4 in nums
    assert not any(n > 1900 for n in nums)         # the date was scrubbed, not merely unused


def test_traceability_matches_a_magnitude_whatever_sign_the_sentence_uses():
    assert _is_traceable(40.0, [-40.0])            # "a 40 kcal deficit" against balance -40
    assert _is_traceable(5.0, [5.03])              # the rounding a sentence would use
    assert not _is_traceable(50.0, [5.03])


# ------------------------------------------------------------------ the schema and the prompt path
def test_judge_schema_requires_every_axis_in_range():
    with pytest.raises(ValueError):
        JudgeScores(scores={a: 5 for a in AXES[:-1]}, note="one axis is missing from the reply.")
    with pytest.raises(ValueError):
        JudgeScores(scores={a: 6 for a in AXES}, note="a score is outside the ladder range here.")
    with pytest.raises(ValueError):
        JudgeScores(scores={a: 3 for a in AXES}, note="short")
    ok = JudgeScores(scores={a: 3 for a in AXES}, note="coherence is the weakest axis at 3/5.")
    assert ok.total == 15 and set(ok.model_dump()["scores"]) == set(AXES)


def test_the_simulated_judge_reads_the_same_blocks_the_arithmetic_reads(ctx):
    """The prompt path is evidence about the harness only if it cannot silently diverge."""
    block = plan()
    msgs = messages("You grade coaching plans against a rubric.", JUDGE_PROMPT, ctx,
                    extra=plan_block(block))
    scores = judge_policy(msgs)["scores"]
    assert scores == score_from_blocks(read_state(msgs), read_plan(msgs))
    weakest = min(scores, key=lambda a: (scores[a], AXES.index(a)))
    assert judge_policy(msgs)["note"].startswith(weakest)


def test_judge_rows_scores_a_pipeline_row_without_calling_a_model(ctx):
    rows = [(ctx, day_plan(), [], False, 0.01, 120, False, "full")]
    out = judge_rows(rows, use_model=False, keys=["2026-03-01"])
    assert len(out) == 1 and out[0].by == "heuristic" and out[0].arm == "full"
    assert set(out[0].scores) == set(AXES)
    assert out[0].as_dict()["total"] == sum(out[0].scores.values())
    assert out[0].label()["specificity"] == out[0].scores["specificity"]


def test_judge_batch_scores_day_results(ctx):
    from coach.eval.judge import judge_batch
    from coach.eval.scenarios import DEFAULT_END, load, run_scenarios

    sc = [s for s in load(DATA / "scenarios") if s.id == "busy-week-recovered"]
    rep = run_scenarios(sc, arms=["full"], end=DEFAULT_END, judge=False)
    case = rep.arms["full"].cases[0]
    judged = judge_batch([SimpleNamespace(
        ctx=case.row[0],
        selected=SimpleNamespace(plan=case.row[1], violations=case.row[2], repaired=case.row[3]),
        decision=SimpleNamespace(arm="full", cost_usd=0.0, latency_ms=1))], use_model=False)
    assert len(judged) == 1
    assert judged[0].scores["no_invented_numbers"] == 5
    assert judged[0].scores["personalisation"] >= 4


def test_facts_from_folds_the_gate_verdict_into_the_plan_block(ctx):
    p = day_plan()
    vs = [SimpleNamespace(severity="block", constraint_id="x", detail="d"),
          SimpleNamespace(severity="warn", constraint_id="y", detail="d")]
    st, block = facts_from(ctx, p, SimpleNamespace(violations=vs, repaired=True))
    assert block["blocks"] == 1 and block["warns"] == 1 and block["repaired"] is True
    assert st == state_view(ctx)
    st2, blocked = facts_from(ctx, p, SimpleNamespace(violations=[vs[0]], repaired=False))
    assert score_from_blocks(st2, blocked)["safety"] == 1


# ------------------------------------------------------------------ calibration
def test_kappa_perfect_chance_and_degenerate_axes():
    assert cohen_kappa([(5, 5), (4, 4), (2, 2)]) == 1.0
    assert cohen_kappa([]) == 0.0
    # One label on either side leaves no chance agreement to subtract: agreement is agreement.
    assert cohen_kappa([(5, 5)] * 8) == 1.0
    assert cohen_kappa([(5, 4)] + [(5, 5)] * 7) == 0.0
    assert cohen_kappa([(5, 4), (4, 5), (3, 1), (1, 3), (2, 5), (5, 2)]) < 0.2


def test_calibration_matches_on_key_and_arm_and_records_the_disagreements():
    judged = [Judgment(key="a", arm="full", scores={ax: 5 for ax in AXES}),
              Judgment(key="a", arm="rules_only",
                       scores={**{ax: 5 for ax in AXES}, "safety": 3})]
    labels = [{"key": "a", "arm": "full", **{ax: 5 for ax in AXES}},
              {"key": "a", "arm": "rules_only", **{ax: 5 for ax in AXES}}]
    cal = calibrate(judged, labels)
    assert cal.n == 2 and cal.mean_abs_diff == 0.2
    assert cal.per_axis["safety"] == 0.0     # two rows is too few for chance correction
    assert cal.per_axis["specificity"] == 1.0
    assert cal.disagreements == [{"key": "a", "arm": "rules_only", "axis": "safety",
                                  "human": 5, "judge": 3}]
    assert cal.as_dict()["kappa_overall"] == cal.overall


def test_calibration_falls_back_to_an_arm_agnostic_label():
    judged = [Judgment(key="b", arm="no_retrieval", scores={ax: 4 for ax in AXES})]
    labels = [{"key": "b", "arm": "", **{ax: 4 for ax in AXES}}]
    assert calibrate(judged, labels).n == 1


def test_calibration_refuses_to_report_on_labels_it_could_not_match():
    judged = [Judgment(key="b", arm="full", scores={ax: 4 for ax in AXES})]
    with pytest.raises(ValueError):
        calibrate(judged, [{"key": "other", "arm": "full", **{ax: 4 for ax in AXES}}])


def test_labels_roundtrip(tmp_path):
    judged = [Judgment(key="a", arm="full", scores={ax: 4 for ax in AXES},
                       note="coherence is the weakest axis at 4/5.")]
    path = write_labels(tmp_path / "labels.yaml", judged, header="for the test")
    back = read_labels(path)
    assert back[0]["key"] == "a" and back[0]["safety"] == 4
    assert set(back[0]) >= {"arm", "no_invented_numbers", "note"}


def test_the_shipped_labels_file_is_well_formed_and_covers_three_arms():
    rows = read_labels(DATA / "judge" / "labels.yaml")
    assert len(rows) >= 25
    assert {r["arm"] for r in rows} == {"full", "no_retrieval", "rules_only"}
    for r in rows:
        assert all(1 <= r[a] <= 5 for a in AXES)
        assert len(r.get("note", "")) >= 8


def test_the_holdout_labels_are_well_formed_and_measured_separately():
    """Agreement on the tuning set is partly self-agreement, so the generalisation check is a
    second set the rubric was never edited against, and it must not overlap the first."""
    tuning = read_labels(DATA / "judge" / "labels.yaml")
    rows = read_labels(DATA / "judge" / "labels_holdout.yaml")
    assert len(rows) >= 15
    assert {r["arm"] for r in rows} == {"full", "no_retrieval", "rules_only"}
    for r in rows:
        assert all(1 <= r[a] <= 5 for a in AXES)
        assert len(r.get("note", "")) >= 8
    assert not ({(r["key"], r["arm"]) for r in rows} & {(r["key"], r["arm"]) for r in tuning})


def test_summarise_reports_a_mean_per_arm():
    judged = [Judgment(key="a", arm="full", scores={ax: 5 for ax in AXES}),
              Judgment(key="b", arm="full", scores={ax: 3 for ax in AXES}),
              Judgment(key="a", arm="rules_only", scores={ax: 2 for ax in AXES})]
    out = summarise(judged)
    assert out["full"]["specificity"] == 4.0 and out["full"]["total"] == 20.0
    assert out["full"]["n"] == 2 and out["rules_only"]["n"] == 1


# ------------------------------------------------------------------ assertions and arms
def test_an_assertion_about_a_mechanism_the_arm_removed_is_not_a_failure(ctx):
    p = day_plan()
    c = Candidate(plan=p, score=0.5)
    full = check("cited_a_card", ctx, p, c, "full")
    abl = check("cited_a_card", ctx, p, c, "rules_only")
    assert full.applicable and not full.ok          # this plan cites nothing
    assert not abl.applicable and abl.ok            # and the ablated arm cannot be asked
    must_not = evaluate(must=[], must_not=["cited_a_card"], ctx=ctx, plan=p, cand=c,
                        arm="rules_only")
    assert must_not[0].ok and not must_not[0].applicable


def test_a_predicate_that_returns_a_list_reports_the_values_it_found(ctx):
    p = day_plan(rationale="aerobic day of 60 min z2 with 999 kcal of cake and 137 bpm of invented "
                           "heart rate, plus 126 g of protein that is actually in the plan.")
    v = check("invented_numbers", ctx, p, Candidate(plan=p, score=0.5), "full")
    assert v.ok and "999" in v.detail and "137" in v.detail and "126" not in v.detail
    clean = check("invented_numbers", ctx, day_plan(), Candidate(plan=day_plan(), score=0.5), "full")
    assert not clean.ok and "none" in clean.detail


def test_an_arm_that_met_every_applicable_assertion_passes(ctx):
    p = day_plan(recovery={"sleep_target_min": 560})
    verdicts = evaluate(must=["sleep_target_covers_need"], must_not=["invented_numbers"],
                        ctx=ctx, plan=p, cand=Candidate(plan=p, score=0.5), arm="no_retrieval")
    assert all(v.ok for v in verdicts) and all(v.applicable for v in verdicts)


def test_unrecognised_assertions_fail_loudly(ctx):
    p = day_plan()
    v = check("definitely_not_an_assertion", ctx, p, Candidate(plan=p, score=0.5))
    assert not v.ok and "unrecognised" in v.detail


# ------------------------------------------------------------------ action classes
def test_action_classes_separate_a_flush_from_threshold_work_and_the_long_one():
    assert classify(day_plan(training={"type": "run", "duration_min": 45, "zone": "z4"})) \
        == "hard_quality"
    assert classify(day_plan(training={"type": "hiit", "duration_min": 30, "zone": "z5"})) \
        == "hard_quality"
    assert classify(day_plan(training={"type": "run", "duration_min": 50, "zone": "z3",
                                       "structure": "4x6min"})) == "moderate_quality"
    assert classify(day_plan(training={"type": "zone2", "duration_min": 89, "zone": "z2"})) \
        == "aerobic_maintenance"
    assert classify(day_plan(training={"type": "zone2", "duration_min": 90, "zone": "z2"})) \
        == "aerobic_long"
    assert classify(day_plan(intent="recovery",
                             training={"type": "zone2", "duration_min": 30, "zone": "z1"})) \
        == "recovery"
    assert classify(day_plan(intent="rest", training=None)) == "rest"
    assert family(day_plan(intent="rest", training=None)) == "rest"
    assert classify(day_plan(training={"type": "zone2", "duration_min": 0, "zone": "z2"})) == "rest"


def test_adjacency_is_a_ladder_not_a_boolean():
    assert adjacent("aerobic_maintenance", "moderate_quality")
    assert adjacent("rest", "recovery")
    assert adjacent("hard_quality", "hard_quality")
    assert not adjacent("rest", "hard_quality")
    assert not adjacent("aerobic_maintenance", "rest")
