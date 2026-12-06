"""P4 acceptance: schema-enforced outputs, bounded repair, per-agent tools, replay, budget."""
from __future__ import annotations

import json
from datetime import date, datetime, time, timedelta
from typing import Literal, Optional

import pytest
from pydantic import BaseModel, Field, ValidationError

from coach.harness import (
    Budget,
    BudgetExceeded,
    DisallowedTool,
    ModelRepairFailed,
    OpenAICompat,
    Runtime,
    SimulatedCoach,
    Tool,
    ToolError,
    Tracer,
    build_registry,
    calls_for,
    estimate_tokens,
    messages_sha,
    new_trace_id,
    parse_json,
    read_trace,
    routing_from_env,
    sha,
)
from coach.harness.tools import Toolbox
from coach.rules import load_catalog
from coach.retrieve import build_index, load_cards
from coach.store.db import Database


class Draft(BaseModel):
    """Stand-in for an agent's typed output."""

    intent: Literal["quality", "aerobic", "rest"]
    duration_min: int = Field(ge=10, le=240)
    note: str = ""


@pytest.fixture()
def memdb():
    return Database(":memory:")


def runtime_for(provider, db, **over) -> Runtime:
    kwargs = {"budget": Budget(max_usd=1.0)}
    kwargs.update(over)
    return Runtime(db=db, provider=provider, tracer=Tracer(dir=None), **kwargs)


# ------------------------------------------------------------------ json parsing
def test_parse_json_plain():
    assert parse_json('{"a": 1}') == {"a": 1}


def test_parse_json_fenced_and_prose_wrapped():
    assert parse_json("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert parse_json('Sure, here you go: {"a": {"b": 2}} hope that helps') == {"a": {"b": 2}}


def test_parse_json_rejects_non_objects():
    for bad in ["[1, 2]", '"just a string"', "3", ""]:
        with pytest.raises(ValueError):
            parse_json(bad)


def test_parse_json_reports_why():
    with pytest.raises(ValueError, match="not valid JSON"):
        parse_json('{"a": }')


def test_estimate_tokens_scales_with_length():
    assert estimate_tokens("") == 0
    assert estimate_tokens("a" * 400) == 100
    assert estimate_tokens("hi") == 1


# ------------------------------------------------------------------ simulated provider
def test_simulated_provider_is_deterministic(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    a = prov.complete("draft", [{"role": "user", "content": "x"}])
    b = prov.complete("draft", [{"role": "user", "content": "x"}])
    assert a.text == b.text and a.cost_usd == b.cost_usd


def test_simulated_provider_seeded_failure_modes_are_reproducible():
    pol = {"draft": lambda s, m, sc: {"intent": "aerobic", "duration_min": 45, "note": "n"}}
    one = SimulatedCoach(policies=pol, malformed_rate=0.5, seed=3)
    two = SimulatedCoach(policies=pol, malformed_rate=0.5, seed=3)
    msgs = [{"role": "user", "content": "same"}]
    assert [one.complete("draft", msgs).finish for _ in range(6)] == \
           [two.complete("draft", msgs).finish for _ in range(6)]


def test_simulated_provider_unknown_stage_raises(memdb):
    with pytest.raises(KeyError, match="no simulated policy"):
        SimulatedCoach(policies={}).complete("draft", [])


def test_openai_compat_needs_configuration(monkeypatch):
    monkeypatch.delenv("COACH_BASE_URL", raising=False)
    monkeypatch.delenv("COACH_API_KEY", raising=False)
    with pytest.raises(ValueError, match="COACH_BASE_URL"):
        OpenAICompat()


# ------------------------------------------------------------------ typed call + repair
def test_json_call_returns_validated_object(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    out = rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    assert isinstance(out.obj, Draft) and out.obj.intent == "rest"
    assert out.repair_passes == 0 and out.meta()["fingerprint"]


def test_json_call_repairs_once_then_succeeds(memdb):
    seen = {"n": 0}

    def policy(stage, messages, schema):
        seen["n"] += 1
        if len(messages) == 1:
            return {"intent": "rest"}  # missing duration_min
        return {"intent": "rest", "duration_min": 30}

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb)
    out = rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    assert out.repair_passes == 1
    assert seen["n"] == 2
    assert out.obj.duration_min == 30


def test_repair_message_carries_the_schema_and_the_error(memdb):
    calls: list[list[dict]] = []

    def policy(stage, messages, schema):
        calls.append(messages)
        return {"intent": "nope", "duration_min": 30}

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb)
    with pytest.raises(ModelRepairFailed):
        rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft, max_repairs=1)
    repair_turn = calls[-1]
    assert repair_turn[0]["role"] == "user"
    assert repair_turn[1]["role"] == "assistant"
    assert "rejected" in repair_turn[2]["content"]
    assert "duration_min" in json.dumps(calls[-1]) or "schema" in repair_turn[2]["content"]


def test_json_call_gives_up_after_max_repairs(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest"}})
    rt = runtime_for(prov, memdb)
    with pytest.raises(ModelRepairFailed) as exc:
        rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft, max_repairs=2)
    assert exc.value.attempts == 3
    assert rt.stats["failures"] == 1


def test_truncated_reply_never_reaches_the_gate(memdb):
    """Half a JSON object must not become a plan, so the gate can only see validated output."""
    prov = SimulatedCoach(
        policies={"draft": lambda s, m, sc: {"intent": "aerobic", "duration_min": 50,
                                             "note": "x" * 300}},
        malformed_rate=1.0)
    rt = runtime_for(prov, memdb)
    with pytest.raises(ModelRepairFailed) as exc:
        rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft, max_repairs=1)
    assert exc.value.stage == "draft"
    raw = exc.value.raw or ""
    assert raw  # the rejected text is kept so the trace shows what the model actually said
    with pytest.raises(ValueError):
        parse_json(raw)  # a half-written object never parses, so it cannot reach the gate


def test_repair_succeeds_when_the_model_recovers(memdb):
    good = {"intent": "aerobic", "duration_min": 50, "note": "easy"}

    def policy(stage, messages, schema):
        return {"intent": "aerobic"} if len(messages) == 1 else good

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb)
    out = rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    assert out.obj.model_dump() == good and out.repair_passes == 1


def test_json_call_without_tracer_still_works(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = Runtime(db=memdb, provider=prov)
    assert rt.json_call("draft", [{"role": "user", "content": "x"}], Draft).obj.intent == "rest"


# ------------------------------------------------------------------ cache + replay
def test_second_identical_call_is_a_cache_hit(memdb):
    calls = {"n": 0}

    def policy(stage, messages, schema):
        calls["n"] += 1
        return {"intent": "rest", "duration_min": 30}

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb)
    msgs = [{"role": "user", "content": "plan"}]
    first = rt.json_call("draft", msgs, Draft)
    second = rt.json_call("draft", list(msgs), Draft)
    assert first.cached is False and second.cached is True
    assert calls["n"] == 1
    assert second.raw == first.raw
    assert rt.stats["cache_hits"] == 1


def test_changed_prompt_is_not_a_cache_hit(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    rt.json_call("draft", [{"role": "user", "content": "a"}], Draft)
    assert rt.json_call("draft", [{"role": "user", "content": "b"}], Draft).cached is False


def test_seed_and_schema_participate_in_the_key(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    msgs = [{"role": "user", "content": "same"}]
    assert rt.json_call("draft", msgs, Draft, seed=1).cached is False
    assert rt.json_call("draft", msgs, Draft, seed=1).cached is True
    assert rt.json_call("draft", msgs, Draft, seed=2).cached is False


def test_temperature_and_stage_are_part_of_the_key(memdb):
    prov = SimulatedCoach(policies={
        "draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30},
        "select": lambda s, m, sc: {"intent": "aerobic", "duration_min": 40}})
    rt = runtime_for(prov, memdb)
    msgs = [{"role": "user", "content": "same"}]
    rt.json_call("draft", msgs, Draft, seed=5)
    assert rt.json_call("draft", msgs, Draft, seed=5, temperature=0.7).cached is False
    assert rt.json_call("select", msgs, Draft, seed=5).cached is False
    assert memdb.cache_size() == 3


def test_replay_is_bit_identical_and_costs_nothing(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {
        "intent": "aerobic", "duration_min": 55, "note": "easy"}})
    rt = runtime_for(prov, memdb)
    before = rt.budget.spent
    rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    events = calls_for(rt.tracer.events)
    assert events
    spent_after_first_call = rt.budget.spent
    results = rt.replay(events)
    assert all(r["ok"] for r in results), results
    assert sum(r["provider_calls"] for r in results) == 0
    assert rt.budget.spent == spent_after_first_call
    assert rt.budget.spent > before


def test_replay_detects_a_cache_miss(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    events = [dict(e) for e in calls_for(rt.tracer.events)]
    empty = Database(":memory:")
    build_index(empty, load_cards())
    bare = Runtime(db=empty, provider=prov, tracer=None, budget=Budget(max_usd=1.0))
    out = bare.replay(events)
    assert out[0]["ok"] is False and out[0]["reason"] == "cache miss"


def test_replay_detects_drift_when_the_cache_is_edited(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    events = calls_for(rt.tracer.events)
    row = rt.db.conn.execute("SELECT key FROM cache ORDER BY rowid DESC LIMIT 1").fetchone()
    rt.db.cache_put(row["key"], "draft", {"text": '{"intent":"quality","duration_min":30}',
                                         "tokens_in": 1, "tokens_out": 1, "cost_usd": 0.0,
                                         "model": "sim-coach-v1", "latency_ms": 0,
                                         "cached": False, "finish": "stop"})
    assert rt.replay(events)[0]["ok"] is False


def test_cache_rows_record_stage_and_tokens(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    rt.json_call("draft", [{"role": "user", "content": "plan"}], Draft)
    assert memdb.cache_size() >= 1
    row = memdb.conn.execute("SELECT stage, tokens_in FROM cache").fetchone()
    assert row["stage"] == "draft" and row["tokens_in"] > 0


def test_cache_disabled_calls_the_provider_every_time(memdb):
    calls = {"n": 0}

    def policy(stage, messages, schema):
        calls["n"] += 1
        return {"intent": "rest", "duration_min": 30}

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb, cache_enabled=False)
    msgs = [{"role": "user", "content": "x"}]
    rt.json_call("draft", msgs, Draft)
    rt.json_call("draft", msgs, Draft)
    assert calls["n"] == 2
    assert memdb.cache_size() == 0


# ------------------------------------------------------------------ routing
def test_per_stage_routing_selects_the_provider(memdb):
    cheap = SimulatedCoach(policies={"appraise": lambda s, m, sc: {"intent": "rest", "duration_min": 30}},
                           model_id="small")
    main = SimulatedCoach(policies={"appraise": cheap.policies["appraise"]}, model_id="big")
    rt = Runtime(db=memdb, provider=main, providers={"big": main, "small": cheap},
                 routing={"appraise": "small"}, budget=Budget(max_usd=1.0), tracer=Tracer(dir=None))
    out = rt.json_call("appraise", [{"role": "user", "content": "x"}], Draft)
    assert out.model == "small"
    assert rt.tracer.events[-1]["provider"] == "small"


def test_routing_to_unknown_provider_raises(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = Runtime(db=memdb, provider=prov, routing={"draft": "ghost"})
    with pytest.raises(KeyError, match="unknown provider"):
        rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)


def test_routing_from_env_parses_pairs(monkeypatch):
    monkeypatch.setenv("COACH_STAGE_ROUTING", "appraise=small, select =small ,draft=big")
    assert routing_from_env() == {"appraise": "small", "select": "small", "draft": "big"}


def test_routing_from_env_is_empty_without_the_variable(monkeypatch):
    monkeypatch.delenv("COACH_STAGE_ROUTING", raising=False)
    assert routing_from_env() == {}


# ------------------------------------------------------------------ budget
def test_budget_accumulates_and_snapshots():
    b = Budget(max_usd=0.01)
    b.add(0.004, "draft")
    b.add(0.004, "draft")
    snap = b.snapshot()
    assert snap["spent_usd"] == pytest.approx(0.008)
    assert snap["by_stage"]["draft"] == pytest.approx(0.008)
    assert snap["remaining_usd"] == pytest.approx(0.002, abs=1e-9)
    assert b.per_call_usd() == pytest.approx(0.004)


def test_budget_hard_cap_stops_the_run():
    b = Budget(max_usd=0.01)
    b.add(0.009, "draft")
    with pytest.raises(BudgetExceeded) as exc:
        b.add(0.005, "select")
    assert exc.value.stage == "select"


def test_budget_soft_cap_records_the_overrun_without_raising():
    b = Budget(max_usd=0.01, hard=False)
    b.add(0.02, "draft")
    assert b.exceeded and b.over_cap and b.spent == pytest.approx(0.02)


def test_budget_warns_before_the_cap():
    b = Budget(max_usd=0.01, warn_at=0.8)
    assert not b.warned
    b.add(0.0085, "draft")
    assert b.warned and not b.exceeded
    with pytest.raises(BudgetExceeded):
        b.add(0.0085, "select")
    assert not b.warned and b.exceeded


def test_budget_rejects_bad_arguments():
    with pytest.raises(ValueError):
        Budget(max_usd=0)
    with pytest.raises(ValueError):
        Budget(max_usd=1, warn_at=0.0)
    with pytest.raises(ValueError):
        Budget(max_usd=1).add(-1)


def test_json_call_is_metered_and_stops_mid_stage(memdb):
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = Runtime(db=memdb, provider=prov, budget=Budget(max_usd=1e-9, hard=True),
                 tracer=Tracer(dir=None))
    with pytest.raises(BudgetExceeded):
        rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)


def test_a_cached_reply_keeps_its_price_but_costs_the_budget_nothing(memdb):
    """Two numbers, two jobs: the recorded price makes arms comparable, the budget tracks money.

    Charging a cache hit against the cap would make a warm re-run abort for a reason that has
    nothing to do with spend, and reporting zero for one would make a replayed arm look free.
    """
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = runtime_for(prov, memdb)
    first = rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)
    spent = rt.budget.spent
    second = rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)
    assert second.cached and second.cost_usd == first.cost_usd
    assert spent > 0 and rt.budget.spent == pytest.approx(spent)


# ------------------------------------------------------------------ tools
@pytest.fixture()
def registry(ctx):
    db = Database(":memory:")
    cards = load_cards()
    build_index(db, cards)
    return build_registry(db, ctx, cards, db.all_vectors(), load_catalog()), ctx


def tool_names(agent: str, registry) -> list[str]:
    reg, _ = registry
    return Toolbox(reg, agent).allowed


def test_namespaces_differ_per_agent(registry):
    training, nutrition = set(tool_names("training", registry)), set(tool_names("nutrition", registry))
    assert "load.project" in training and "load.project" not in nutrition
    assert "nutrition.balance" in nutrition and "nutrition.balance" not in training
    assert {"state.detail", "guidelines.search", "plan.check"} <= (training & nutrition)


def test_disallowed_tool_is_a_refusal_not_a_silent_value(registry):
    reg, _ = registry
    box = Toolbox(reg, "nutrition")
    with pytest.raises(DisallowedTool, match="namespace"):
        box.call("load.project", {"duration_min": 40, "zone": "z5"})
    assert box.refused("load.project")


def test_unknown_tool_raises(registry):
    reg, _ = registry
    with pytest.raises(ToolError, match="unknown tool"):
        Toolbox(reg, "training").call("calendar.teleport", {})


def test_tool_argument_validation(registry):
    reg, _ = registry
    box = Toolbox(reg, "training")
    with pytest.raises(ToolError, match="missing required"):
        box.call("load.project", {"duration_min": 40})
    with pytest.raises(ToolError, match="unknown parameter"):
        box.call("load.project", {"duration_min": 40, "zone": "z2", "oops": 1})
    with pytest.raises(ToolError, match="expected integer"):
        box.call("load.project", {"duration_min": "40", "zone": "z2"})
    with pytest.raises(ToolError, match="expected integer"):
        box.call("load.project", {"duration_min": True, "zone": "z2"})


def test_tool_specs_are_json_schema(registry):
    reg, _ = registry
    spec = Toolbox(reg, "training").spec()
    assert all(s["type"] == "function" for s in spec)
    one = next(s for s in spec if s["function"]["name"] == "load.project")
    assert one["function"]["parameters"]["required"] == ["duration_min", "zone"]
    assert one["function"]["parameters"]["additionalProperties"] is False


def test_prompt_block_lists_only_allowed_tools(registry):
    reg, _ = registry
    text = Toolbox(reg, "recovery").prompt_block()
    assert "guidelines.search" in text and "load.project" not in text


def test_state_detail_describes_the_day(registry):
    reg, ctx = registry
    out = Toolbox(reg, "appraisal").call("state.detail", {})
    assert out["date"] == ctx.date.isoformat()
    assert 0 <= out["readiness"] <= 100
    assert out["limiter"] in ("sleep", "autonomic", "load", "life_stress", "nutrition", "none")


def test_calendar_window_matches_the_feature_engine(registry):
    from coach.features.calendar_load import window_for

    reg, ctx = registry
    out = Toolbox(reg, "training").call("calendar.window", {"horizon_days": 7})
    assert out["max_session_min"] == ctx.calendar.max_session_min
    assert out["travel"] == ctx.calendar.travel
    assert len(out["free_slots"]) == len(ctx.calendar.free_slots)


def test_readiness_detail_names_the_dominant_limiter(registry):
    reg, ctx = registry
    out = Toolbox(reg, "recovery").call("readiness.detail", {})
    assert out["limiter"] == ctx.signals.limiter
    assert out["score"] == pytest.approx(ctx.signals.readiness, abs=1.0)
    assert all(v > 0 for v in out["penalties"].values())


def test_search_tool_returns_citable_cards(registry):
    reg, ctx = registry
    rows = Toolbox(reg, "training").call("guidelines.search", {"query": "sleep debt bedtime", "k": 3})
    assert len(rows) == 3
    assert all({"id", "title", "body", "apply_when", "do_not_apply_when"} <= set(r) for r in rows)
    ids = {c.id for c in load_cards()}
    assert all(r["id"] in ids for r in rows)


def test_search_tool_rejects_an_empty_query(registry):
    reg, _ = registry
    with pytest.raises(ToolError, match="must not be empty"):
        Toolbox(reg, "training").call("guidelines.search", {"query": "   "})


def test_load_projection_matches_the_constraint_engine(registry):
    """The number the model is told must be the number the gate will use."""
    from coach.rules import projected_session_load, week_to_date_load
    from coach.schema.plan import DayPlan

    reg, ctx = registry
    out = Toolbox(reg, "training").call("load.project", {"duration_min": 45, "zone": "z4"})
    probe = DayPlan(
        date=ctx.date, intent="quality",
        training={"type": "session", "duration_min": 45, "zone": "z4"},
        nutrition={"kcal": 2200, "protein_g": 100, "carb_g": 260, "fat_g": 75},
        recovery={"sleep_target_min": 470}, rationale="a probe built to match the tool", confidence=0.5)
    assert out["session_load"] == pytest.approx(projected_session_load(probe, ctx), rel=1e-6)
    assert out["projected_weekly_load"] == pytest.approx(week_to_date_load(ctx) + out["session_load"])
    assert out["session_kcal"] > 0


def test_load_projection_refuses_impossible_durations(registry):
    reg, _ = registry
    with pytest.raises(ToolError, match="1..600"):
        Toolbox(reg, "training").call("load.project", {"duration_min": 0, "zone": "z2"})


def test_plan_check_agrees_with_the_gate(registry):
    reg, ctx = registry
    bad = {
        "date": ctx.date.isoformat(), "intent": "quality",
        "training": {"type": "hiit", "duration_min": 60, "zone": "z5", "structure": "8x3min"},
        "nutrition": {"kcal": 780, "protein_g": 40, "carb_g": 80, "fat_g": 32},
        "recovery": {"sleep_target_min": 420}, "rationale": "a hard day that breaks several rules",
        "confidence": 0.5,
    }
    out = Toolbox(reg, "training").call("plan.check", {"plan": bad})
    assert out["ok"] is False and out["blocks"] >= 2
    assert {v["constraint_id"] for v in out["violations"]} & {"kcal-floor-block", "protein-target-block"}


def test_plan_check_reports_invalid_input_instead_of_crashing(registry):
    reg, _ = registry
    out = Toolbox(reg, "training").call("plan.check", {"plan": {"intent": "sidestep"}})
    assert out["ok"] is False and "DayPlan" in out["error"]


def test_energy_tool_and_nutrition_state_agree(registry):
    reg, ctx = registry
    out = Toolbox(reg, "nutrition").call("nutrition.balance", {})
    assert out["protein_per_kg"] == pytest.approx(ctx.nutrition_state.protein_per_kg, rel=1e-6)
    assert out["kcal_intake"] == pytest.approx(ctx.nutrition_state.kcal_intake, abs=1)


def test_session_energy_estimate(registry):
    reg, _ = registry
    out = Toolbox(reg, "nutrition").call("energy.for_session", {"duration_min": 60, "zone": "z4"})
    assert 400 < out["kcal"] < 900
    assert out["daily_target_ceiling"] > out["kcal"]


def test_history_tool_is_empty_without_decisions(ctx):
    db = Database(":memory:")
    cards = load_cards()
    build_index(db, cards)
    reg = build_registry(db, ctx, cards, db.all_vectors(), load_catalog())
    assert Toolbox(reg, "appraisal").call("history.recent", {"n": 5}) == []


def test_history_tool_returns_committed_days(ctx):
    from coach.schema.plan import DayPlan, Decision, NutritionTarget, RecoveryProtocol

    db = Database(":memory:")
    cards = load_cards()
    build_index(db, cards)
    day = ctx.date - timedelta(days=2)
    plan = DayPlan(
        date=day, intent="aerobic", training={"type": "zone2", "duration_min": 50, "zone": "z2"},
        nutrition=NutritionTarget(kcal=2200, protein_g=110, carb_g=260, fat_g=70),
        recovery=RecoveryProtocol(sleep_target_min=470),
        rationale="held the aerobic day inside the weekly step-up budget", confidence=0.6)
    db.save_decision(Decision(date=day, plan=plan, trace_id="t1",
                              created_at=datetime.combine(day, time(8, 0)),
                              model="sim-coach-v1"))
    reg = build_registry(db, ctx, cards, db.all_vectors(), load_catalog())
    rows = Toolbox(reg, "appraisal").call("history.recent", {"n": 5})
    assert len(rows) == 1 and rows[0]["intent"] == "aerobic"


def test_tool_calls_are_traced(registry):
    reg, ctx = registry
    tracer = Tracer(dir=None)
    box = Toolbox(reg, "training", tracer=tracer, trace_id="trace-me")
    box.call("guidelines.search", {"query": "taper"})
    with pytest.raises(ToolError):
        box.call("load.project", {"duration_min": 5})
    events = tracer.events
    assert len(events) == 2
    assert events[0]["kind"] == "tool_call" and events[0]["error"] is None
    assert events[1]["error"] and events[1]["tool"] == "load.project"
    assert all(e["trace_id"] == "trace-me" for e in events)
    assert tracer.summary()["tool_refusals"] == 0
    box2 = Toolbox(reg, "nutrition", tracer=tracer)
    with pytest.raises(DisallowedTool):
        box2.call("load.project", {"duration_min": 40, "zone": "z5"})
    assert tracer.summary()["tool_refusals"] == 1


def test_tools_read_only_state(registry):
    """No tool may mutate the context: the gate validates the same object the agents saw."""
    reg, ctx = registry
    before = ctx.model_dump_json()
    box = Toolbox(reg, "training")
    for name in box.allowed:
        args = {"query": "sleep", "k": 2} if name == "guidelines.search" else (
            {"duration_min": 40, "zone": "z2"} if name == "load.project" else (
                {"plan": {}} if name == "plan.check" else (
                    {"duration_min": 40, "zone": "z2"} if name == "energy.for_session" else {})))
        try:
            box.call(name, args)
        except ToolError:
            pass
    assert ctx.model_dump_json() == before


# ------------------------------------------------------------------ tracing
def test_sha_and_messages_sha_are_stable():
    assert sha("abc") == sha("abc") and sha("abc") != sha("abd")
    msgs = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    assert messages_sha(msgs) == messages_sha(list(msgs))
    assert messages_sha(msgs) != messages_sha(msgs[::-1])


def test_trace_id_uniqueness_and_shape():
    ids = {new_trace_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(i.startswith("tr-") and len(i) > 12 for i in ids)


def test_tracer_writes_and_reads_jsonl(tmp_path):
    tracer = Tracer(dir=tmp_path, run_id="run-1")
    tracer.record("model_call", stage="draft", cost_usd=0.001, messages=[{"role": "user", "content": "x"}])
    tracer.record("tool_call", tool="state.detail")
    path = tracer.path
    assert path.exists()
    rows = read_trace(path)
    assert [r["kind"] for r in rows] == ["model_call", "tool_call"]
    assert rows[0]["run_id"] == "run-1" and rows[0]["trace_id"] == tracer.trace_id
    assert json.loads(path.read_text(encoding="utf-8").splitlines()[0])["stage"] == "draft"


def test_tracer_memory_mode_and_flush(tmp_path):
    tracer = Tracer(dir=None)
    tracer.record("model_call", stage="draft")
    assert tracer.path is None
    assert tracer.write() is None
    moved = Tracer(dir=tmp_path, run_id="run-2")
    moved.events = list(tracer.events)
    assert moved.write().exists()


def test_trace_summary_aggregates(tmp_path):
    tracer = Tracer(dir=tmp_path)
    for i in range(3):
        tracer.record("model_call", stage="draft", repair_passes=1, cost_usd=0.002,
                      tokens_in=100, tokens_out=20, latency_ms=5, cached=(i == 2),
                      error=("bad" if i == 0 else None))
    tracer.record("model_failure", stage="select", attempts=2, error="gave up")
    s = tracer.summary()
    assert s["calls"] == 3 and s["stages"] == 1
    assert s["repairs"] == 3 and s["rejected_attempts"] == 1
    assert s["cache_hits"] == 1 and s["failures"] == 1
    assert s["tokens_in"] == 300 and s["cost_usd"] == pytest.approx(0.006)


def test_calls_for_filters_by_trace():
    events = [
        {"kind": "model_call", "trace_id": "a", "stage": "draft"},
        {"kind": "tool_call", "trace_id": "a"},
        {"kind": "model_call", "trace_id": "b", "stage": "select"},
    ]
    assert len(calls_for(events)) == 2
    assert [e["stage"] for e in calls_for(events, "b")] == ["select"]


def test_repair_attempts_are_separate_trace_events(memdb):
    seen = {"n": 0}

    def policy(stage, messages, schema):
        seen["n"] += 1
        return {"intent": "rest"} if len(messages) == 1 else {"intent": "rest", "duration_min": 30}

    rt = runtime_for(SimulatedCoach(policies={"draft": policy}), memdb)
    rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)
    events = calls_for(rt.tracer.events)
    assert len(events) == 2
    assert events[0]["error"] and events[0]["repair_passes"] == 0
    assert events[1]["error"] is None and events[1]["repair_passes"] == 1
    assert rt.tracer.summary()["failures"] == 0


def test_runtime_tracer_trace_id_is_shared(memdb):
    tracer = Tracer(dir=None, trace_id="decision-42")
    prov = SimulatedCoach(policies={"draft": lambda s, m, sc: {"intent": "rest", "duration_min": 30}})
    rt = Runtime(db=memdb, provider=prov, tracer=tracer, budget=Budget(max_usd=1))
    out = rt.json_call("draft", [{"role": "user", "content": "x"}], Draft)
    assert out.trace_id == "decision-42"
    assert rt.tracer.events[-1]["trace_id"] == "decision-42"
