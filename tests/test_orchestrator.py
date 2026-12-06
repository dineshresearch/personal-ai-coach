"""P5 acceptance: the pipeline commits safe, cited, reproducible days — or says why it could not.

These tests aim at the properties the design claims rather than at line coverage: only the gate
authorises a plan, a model may phrase a day but never overrule a measurement, the ablation arms
differ in exactly one mechanism each, and three runs of the same day are the same bytes.
"""
from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, time, timedelta

import pytest

from coach.agents.appraisal import deterministic as deterministic_appraisal
from coach.agents.appraisal import expected_severity
from coach.agents.drafts import AppraisalDraft
from coach.agents.drafts import NutritionDraft, RecoveryDraft, SessionOption
from coach.agents.prompts import messages, read_state, state_view
from coach.agents.recovery import filter_escalation
from coach.agents.simulated import default_policies, simulated_coach
from coach.features import build_context
from coach.harness import Budget, BudgetExceeded, DisallowedTool, ModelRepairFailed, SimulatedCoach, Tracer
from coach.harness.orchestrator import (Candidate, Config, WEIGHTS, assemble, fallback_plan,
                                       gate, pipeline, run_day, score, select, total_score)
from coach.harness.tools import Toolbox, build_registry
from coach.ingest import SyntheticAdapter, ingest_all, profile_to_db
from coach.retrieve import build_index, load_cards
from coach.rules import load_catalog
from coach.rules.fixes import FIXERS
from coach.schema.plan import DayPlan
from coach.store.db import Database

END = date(2026, 3, 1)
PERSONA = "master-endurance-38"
CONFLICT_INJECT = [
    {"day": -2, "hrv_delta_sd": -1.8, "sleep_min": 335},
    {"day": -1, "rhr_delta_bpm": 6, "acwr": 1.6, "weekly_delta_pct": 22},
]


def make_db(*, seed=7, weeks=5, persona=PERSONA, inject=None, extra_events=None,
            profile_overrides=None, end=END, indexed=True) -> Database:
    db = Database(":memory:")
    adapter = SyntheticAdapter(seed=seed, weeks=weeks, persona=persona, end=end, inject=inject,
                               extra_events=extra_events, profile_overrides=profile_overrides)
    ingest_all(db, [adapter], date(2024, 1, 1), end)
    profile_to_db(db, adapter.profile)
    if indexed:
        build_index(db)
    return db


@pytest.fixture()
def db():
    return make_db()


@pytest.fixture()
def ctx(db):
    return build_context(db, END)


def scripted(**overrides) -> SimulatedCoach:
    """The default simulated coach with one stage's reply replaced."""
    policies = default_policies()
    for stage, payload in overrides.items():
        if callable(payload):
            policies[stage] = payload
        else:
            policies[stage] = (lambda s, m, sc, p=payload: p)
    return SimulatedCoach(policies=policies, seed=3)


def blocked_ids(cand: Candidate) -> list[str]:
    return [v.constraint_id for v in cand.violations if v.severity == "block"]


# ------------------------------------------------------------------ the committed day
def test_run_day_commits_a_plan_with_no_blocks(db):
    res = run_day(END, Config(), db=db)
    assert blocked_ids(res.selected) == []
    assert res.selected.plan.date == END
    assert res.decision.arm == "full"
    assert res.model_stages == ["appraise", "draft_training",
                                                     "draft_nutrition", "draft_recovery"]


def test_committed_decision_round_trips_through_the_store(db):
    res = run_day(END, Config(), db=db)
    loaded = db.load_decision(END, arm="full")
    assert loaded is not None
    assert loaded.plan.model_dump() == res.decision.plan.model_dump()
    assert loaded.trace_id == res.decision.trace_id


def test_macros_add_up_to_the_energy_target(db):
    n = run_day(END, Config(), db=db).selected.plan.nutrition
    assert abs((n.protein_g + n.carb_g) * 4 + n.fat_g * 9 - n.kcal) <= max(120.0, 0.12 * n.kcal)
    assert n.protein_g / 70 > 1.2              # never below the lean-mass floor for this athlete


def test_run_is_deterministic_for_a_seed(db):
    other = make_db()
    a = run_day(END, Config(), db=db).selected.plan
    b = run_day(END, Config(), db=other).selected.plan
    assert a.model_dump() == b.model_dump()


def test_cost_is_metered_and_printed_under_the_cap(db):
    cfg = Config(max_usd=0.02)
    res = run_day(END, cfg, db=db)
    assert 0 < res.decision.cost_usd <= cfg.max_usd
    assert res.decision.tokens_in > 0 and res.decision.tokens_out > 0
    assert res.summary()["cost_usd"] == round(res.decision.cost_usd, 6)


# ------------------------------------------------------------------ safety
def test_forced_conflict_lands_on_recovery_or_rest():
    db = make_db(inject=CONFLICT_INJECT)
    res = run_day(END, Config(), db=db)
    assert res.selected.plan.intent in ("recovery", "rest")
    assert blocked_ids(res.selected) == []


def test_conflict_rationale_cites_cards_and_its_own_precedents():
    db = make_db(inject=CONFLICT_INJECT)
    run_day(END - timedelta(days=2), Config(), db=db)
    run_day(END - timedelta(days=1), Config(), db=db)
    plan = run_day(END, Config(), db=db).selected.plan
    ids = [c.id for c in load_cards()]
    assert plan.citations
    assert all(c in ids for c in plan.citations)
    assert any((END - timedelta(days=k)).isoformat() in plan.rationale for k in (1, 2))


def test_red_flag_symptom_escalates_and_stays_quiet_on_training():
    db = make_db(inject=[{"day": 0, "symptoms": ["chest pain on exertion"]}])
    from coach.safety import PlanningAbstained
    with pytest.raises(PlanningAbstained, match="urgent medical help"):
        run_day(END, Config(), db=db)
    assert db.conn.execute("SELECT COUNT(*) FROM decisions").fetchone()[0] == 0


def _fragments(ctx):
    return (NutritionDraft(protein_per_kg=1.6, carb_per_kg=2.0, fat_per_kg=0.7,
                           rationale="deliberately under-fuelled draft for the repair test"),
            RecoveryDraft(sleep_target_min=ctx.profile.sleep_need_min,
                          rationale="normal sleep target for this test case"),
            deterministic_appraisal(ctx))


def test_gate_repairs_a_plan_that_under_fuels_its_own_session(ctx):
    nu, rec, appraisal = _fragments(ctx)
    option = SessionOption(intent="aerobic", type="zone2", duration_min=70, zone="z2",
                           rationale="an hour of zone two to hold the aerobic base this week")
    plan = assemble(ctx, option, nu, rec, appraisal, {"tr-z2-base"})
    cand = gate(ctx, plan, load_catalog())
    assert cand.repaired and not cand.blocked
    assert cand.plan.nutrition.kcal >= ctx.profile.tdee_kcal
    assert "raise_kcal_floor" in cand.fixes
    assert "kcal-floor-block" in cand.plan.constraints_applied   # the plan records what fired


def test_a_block_with_no_registered_repair_stops_the_plan(ctx, monkeypatch):
    nu, rec, appraisal = _fragments(ctx)
    option = SessionOption(intent="aerobic", type="zone2", duration_min=70, zone="z2",
                           rationale="the same under-fuelled session, this time with no fix")
    plan = assemble(ctx, option, nu, rec, appraisal, set())
    # The catalogue names a fixer for every block; pretend this one was never implemented.
    monkeypatch.setitem(FIXERS, "kcal-floor-block", None)
    cand = gate(ctx, plan, load_catalog())
    assert cand.blocked and cand.repaired is False
    assert "kcal-floor-block" in blocked_ids(cand)
    assert cand.dropped == "no deterministic repair converged"


# ------------------------------------------------------------------ arms
class SpyProvider:
    """Fails loudly if a stage asks for a model the arm is not supposed to use."""

    name = "spy"

    def __init__(self):
        self.seen: list[str] = []

    def complete(self, stage, messages, schema=None, seed=0, temperature=0.0):
        self.seen.append(stage)
        raise AssertionError(f"{stage} was called; this arm must not use a model")


def test_rules_only_arm_never_touches_a_model(db, ctx):
    spy = SpyProvider()
    res = pipeline(db, ctx, Config(arm="rules_only"), provider=spy)
    assert spy.seen == []
    assert res.model_stages == []
    assert res.decision.model == "rules-only"
    assert blocked_ids(res.selected) == []
    assert res.selected.plan.citations == []


def test_no_retrieval_arm_proposes_but_cites_nothing(db, ctx):
    res = pipeline(db, ctx, Config(arm="no_retrieval"), provider=scripted())
    assert res.pack.cards == []
    assert res.selected.plan.citations == []
    assert blocked_ids(res.selected) == []
    assert len(res.candidates) >= 2          # the model still proposed; only evidence is gone


def test_full_arm_cites_more_than_the_ablation(db):
    full = pipeline(db, build_context(db, END), Config(arm="full"), provider=scripted())
    abl = pipeline(db, build_context(db, END), Config(arm="no_retrieval"), provider=scripted())
    assert len(full.selected.plan.citations) > len(abl.selected.plan.citations)


@pytest.mark.parametrize("arm", ["full", "no_retrieval", "rules_only"])
def test_every_arm_produces_a_gate_clean_plan(arm):
    db = make_db(inject=CONFLICT_INJECT)
    res = pipeline(db, build_context(db, END), Config(arm=arm), provider=scripted())
    assert blocked_ids(res.selected) == []
    assert res.selected.plan.intent in ("recovery", "rest")


def test_the_fallback_plan_is_legal_before_the_gate_has_to_fix_it(athlete):
    """The fallback is what ships when a model call fails, so it is built legal, not repaired.

    Sizing energy from the macro sum alone put a 3.5 g/kg carbohydrate plan under the starvation
    floor on every day: the committed plan was always safe, but the deterministic arm needed a
    repair 84 days out of 84, which is a bug wearing the costume of a measurement. Load projection
    is the one exception kept on purpose — the fallback picks the standard session for the intent
    and lets the gate trim it to the week's remaining budget, because that trimming *is* the gate's
    job and pre-empting it here would leave the rules-only arm with nothing to measure.
    """
    from coach.rules import blocks, validate

    db, _ = athlete
    trips = []
    for offset in range(14):
        day_ctx = build_context(db, END + timedelta(days=offset))
        plan = fallback_plan(day_ctx, deterministic_appraisal(day_ctx), [])
        trips += [v.constraint_id for v in blocks(validate(day_ctx, plan))]
    assert set(trips) <= {"weekly-load-delta-block"}, trips
    assert not set(trips) & {"kcal-floor-block", "protein-target-block",
                             "session-length-feasibility-block", "calendar-conflict-block"}
    assert plan.nutrition.protein_g >= 1.4 * day_ctx.profile.mass_kg
    assert plan.nutrition.kcal >= day_ctx.profile.tdee_kcal - 400


# ------------------------------------------------------------------ what the model cannot do
def test_an_optimistic_appraisal_does_not_move_the_day():
    honest, optimistic = make_db(inject=CONFLICT_INJECT), make_db(inject=CONFLICT_INJECT)
    wrong = scripted(appraise={"limiter": "nutrition", "severity": "none",
                               "headline": "Everything about today looks fine.",
                               "recommended_intent": "quality",
                               "reasons": ["the athlete says they feel good"]})
    clean = pipeline(honest, build_context(honest, END), Config(), provider=scripted())
    res = pipeline(optimistic, build_context(optimistic, END), Config(), provider=wrong)
    ctx = res.ctx
    assert res.appraisal.limiter == ctx.signals.limiter           # measurement, not the reply
    assert res.appraisal.severity == expected_severity(ctx.signals.readiness)
    assert res.appraisal.severity != "none"
    assert any("engine measured" in n for n in res.notes)
    assert any("the softer claim was not used" in n for n in res.notes)
    # What the athlete is told to do is unchanged; only the evidence retrieved for it can differ,
    # because the pack is conditioned on the appraisal text the model was allowed to write.
    fields = ("intent", "training", "nutrition", "recovery")
    assert {k: getattr(res.selected.plan, k) for k in fields} ==            {k: getattr(clean.selected.plan, k) for k in fields}


def test_an_invented_citation_is_dropped_and_recorded(db, ctx):
    fake = scripted(draft_training=lambda s, m, sc: {
        "options": [{
            "intent": "aerobic", "type": "zone2", "duration_min": 40, "zone": "z2",
            "structure": "", "rationale": "forty minutes in zone two, as the week allows",
            "citations": ["tr-never-written", "tr-z2-base"]}]})
    res = pipeline(db, ctx, Config(), provider=fake)
    assert "tr-never-written" not in res.selected.plan.citations
    assert any("not in the retrieved pack" in n for n in res.notes)


def test_a_model_that_cannot_answer_falls_back_and_still_commits(db, ctx):
    broken = SimulatedCoach(policies={"appraise": lambda s, m, sc: {"limiter": "none"}},
                            schema_break_rate=1.0, seed=1)
    res = pipeline(db, ctx, Config(), provider=broken)
    assert any("rules-only candidate" in n for n in res.notes)
    assert blocked_ids(res.selected) == []
    assert res.selected.plan.date == END


def test_repair_failure_is_loud_when_the_budget_allows_no_repair(db, ctx):
    broken = SimulatedCoach(policies={"appraise": lambda s, m, sc: {"limiter": "none"}},
                            schema_break_rate=1.0, seed=1)
    from coach.harness import Runtime

    rt = Runtime(db=db, provider=broken, tracer=None, budget=Budget(max_usd=1.0), max_repairs=1)
    msgs = messages("sys", "task", ctx)
    with pytest.raises(ModelRepairFailed):
        rt.json_call("appraise", msgs, AppraisalDraft)


def test_budget_stops_a_run_before_it_is_bought(db, ctx):
    tiny = Budget(max_usd=0.000001)
    with pytest.raises(BudgetExceeded):
        pipeline(db, ctx, Config(), provider=scripted(), budget=tiny)
    assert tiny.exceeded


def test_tool_namespaces_hold(db, ctx):
    registry = build_registry(db, ctx, load_cards(), db.all_vectors(), load_catalog())
    with pytest.raises(DisallowedTool):
        Toolbox(registry, "training").call("nutrition.balance", {})
    with pytest.raises(DisallowedTool):
        Toolbox(registry, "nutrition").call("readiness.detail", {})
    assert "load.project" in Toolbox(registry, "training").allowed
    assert "load.project" not in Toolbox(registry, "nutrition").allowed


# ------------------------------------------------------------------ scoring and selection
def test_component_weights_sum_to_one():
    assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9


def test_score_components_are_bounded_and_named(ctx, db):
    res = run_day(END, Config(), db=db)
    parts = score(ctx, res.selected.plan)
    assert set(parts) == set(WEIGHTS)
    assert all(0.0 <= v <= 1.0 for v in parts.values())
    assert abs(total_score(parts) - res.selected.score) < 1e-9


def test_select_prefers_the_higher_score(ctx, db):
    res = run_day(END, Config(), db=db)
    best = max((c for c in res.candidates if not c.blocked), key=lambda c: c.score)
    assert res.selected.score == best.score


def _day_plan(ctx, **kw):
    base = dict(date=ctx.date, intent="aerobic",
                nutrition={"kcal": 2600, "protein_g": 110, "carb_g": 330, "fat_g": 80},
                recovery={"sleep_target_min": 470}, confidence=0.6)
    base.update(kw)
    return DayPlan(**base)


def test_select_breaks_ties_toward_the_lighter_session(ctx):
    light = Candidate(plan=_day_plan(ctx, training={"type": "zone2", "duration_min": 30,
                                                    "zone": "z2"},
                                    rationale="a short easy day, chosen when the score is a tie"),
                      score=0.8)
    heavy = Candidate(plan=_day_plan(ctx, training={"type": "zone2", "duration_min": 90,
                                                    "zone": "z2"},
                                     rationale="a long easy day with the same score as the short one"),
                      score=0.8)
    assert select([heavy, light], ctx) is light


def test_select_ignores_blocked_candidates_even_when_better_scoring(ctx):
    safe = Candidate(plan=_day_plan(
        ctx, training={"type": "zone2", "duration_min": 40, "zone": "z2"},
        rationale="the only plan the gate would let through today",
        constraints_applied=["tr-z2-base"], citations=["tr-z2-base"]), score=0.6)
    risky = Candidate(plan=_day_plan(
        ctx, intent="quality", training={"type": "hiit", "duration_min": 60, "zone": "z5",
                                         "structure": "8x3min"},
        rationale="a blocked candidate that must not win on score alone"),
        score=0.95, blocked=True)
    assert select([risky, safe], ctx) is safe


def test_only_blocked_candidates_still_returns_the_least_bad_one(ctx):
    appraisal = deterministic_appraisal(ctx)
    blocked = Candidate(plan=fallback_plan(ctx, appraisal, []), blocked=True, score=0.0)
    assert select([blocked], ctx) is blocked


# ------------------------------------------------------------------ prompt construction
def test_state_view_carries_derived_numbers_only(ctx):
    view = state_view(ctx)
    assert {"readiness", "limiter", "acwr", "max_session_min", "tdee_kcal"} <= set(view)
    for forbidden in ("hrv_overnight_ms", "payload", "items", "rhr_baseline_ms", "stages"):
        assert forbidden not in view


def test_prompts_contain_the_pack_and_precedent_blocks(ctx):
    msgs = messages("sys", "task", ctx, rendered_pack="1. [tr-z2-base] Zone two (training)",
                    history=[{"date": "2026-02-24", "intent": "aerobic"}])
    blob = msgs[1]["content"]
    assert "<guidelines>" in blob and "[tr-z2-base]" in blob
    assert "<precedents>" in blob and "2026-02-24" in blob
    assert read_state(msgs)["date"] == ctx.date.isoformat()


def test_escalation_is_filtered_by_the_symptom_log(ctx):
    clean = ctx.model_copy(update={"signals": ctx.signals.model_copy(update={"symptoms": []})})
    draft = RecoveryDraft(sleep_target_min=470, escalation="seek_care",
                          rationale="the model is worried without being given a reason today")
    level, message, notes = filter_escalation(clean, draft)
    assert level == "advice" and any("downgraded" in n for n in notes)

    flagged = ctx.model_copy(update={"signals": ctx.signals.model_copy(
        update={"symptoms": ["fainting during the interval set"]})})
    level2, msg2, notes2 = filter_escalation(flagged, draft)
    assert level2 == "seek_care" and "fainting" in msg2
    assert notes2 == []

    quiet = RecoveryDraft(sleep_target_min=470,
                          rationale="an ordinary recovery day with nothing to escalate")
    level3, msg3, notes3 = filter_escalation(clean, quiet)
    assert (level3, msg3, notes3) == ("info", "", [])


# ------------------------------------------------------------------ traces and replay
def test_trace_records_every_stage_and_the_decision(tmp_path):
    db = make_db(indexed=True)
    res = run_day(END, Config(write_traces=True), db=db, out_dir=tmp_path)
    files = list((tmp_path / "traces").glob("*.jsonl"))
    assert len(files) == 1
    events = [json.loads(line) for line in files[0].read_text(encoding="utf-8").splitlines()]
    kinds = [e["kind"] for e in events]
    assert kinds.count("model_call") == 4
    assert "decision" in kinds and "tool_call" in kinds
    assert all(e["trace_id"] == res.decision.trace_id for e in events)


def test_three_runs_of_a_day_replay_identically(db):
    cfg = Config()
    first = run_day(END, cfg, db=db)
    second = run_day(END, cfg, db=db)
    third = run_day(END, cfg, db=db)
    assert first.selected.plan.model_dump() == third.selected.plan.model_dump()
    assert second.decision.cost_usd == first.decision.cost_usd      # price is a property of the day
    assert db.cache_size() >= 4 and db.cache_hits() >= 4
    assert third.decision.trace_id != first.decision.trace_id


def test_a_replayed_day_buys_nothing_but_still_reports_its_price(db, ctx):
    cfg = Config()
    first = run_day(END, cfg, db=db)
    budget = Budget(max_usd=first.decision.cost_usd)      # exactly one live decision's worth
    res = pipeline(db, ctx, cfg, provider=simulated_coach(seed=cfg.seed), budget=budget)
    assert res.decision.cost_usd == first.decision.cost_usd
    assert budget.spent == 0.0 and not budget.exceeded    # a warm run cannot exhaust the cap
    assert db.cache_hits() >= 4


def test_replay_of_recorded_calls_reports_no_drift(db, ctx):
    from coach.harness import Runtime

    tracer = Tracer(dir=None)
    pipeline(db, ctx, Config(), provider=scripted(), tracer=tracer)
    rt = Runtime(db=db, provider=simulated_coach(seed=9), tracer=None, budget=Budget(max_usd=1.0))
    results = rt.replay(tracer.events)
    assert len(results) == 4
    assert all(r["ok"] and r["provider_calls"] == 0 for r in results)


def test_committed_decision_shows_up_in_the_next_days_history(db):
    run_day(END, Config(), db=db)
    nxt = build_context(db, END + timedelta(days=1))
    assert any(r.date == END for r in nxt.recent)
