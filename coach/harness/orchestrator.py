"""The pipeline: perceive, appraise, retrieve, propose, validate, score, select, commit.

Everything that is judgement-heavy is done by code; the model supplies options and prose. That
ordering is the point:

* appraisal starts from the measured limiter, so a model that names a different one is wrong in
  the trace rather than in the plan;
* proposals are fragments (session options, g/kg, a sleep target) that the orchestrator assembles
  into a `DayPlan` the schema can actually check;
* every candidate goes through the same gate before it can be scored, and a candidate that cannot
  be repaired is dropped instead of softened;
* selection maximises a documented score, not the model's stated preference;
* the rules-only fallback is reachable at any point, which is what makes the ablation arms in
  `eval` honest comparisons rather than straw men.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Optional

from ..agents import appraisal as appraise_agent
from ..agents import nutrition as nutrition_agent
from ..agents import recovery as recovery_agent
from ..agents import training as training_agent
from ..agents.drafts import NutritionDraft, RecoveryDraft, SessionOption
from ..features import build_context
from ..features.calendar_load import earliest_feasible
from ..retrieve.cards import load_cards
from ..retrieve.hybrid import render_pack, retrieve_for
from ..rules.constraints import session_kcal
from ..rules.engine import (load_catalog, projected_session_load, repair, validate,
                            week_to_date_load)
from ..schema.context import Appraisal, DayContext, RetrievalPack
from ..schema.plan import (DayPlan, Decision, Escalation, NutritionTarget, RecoveryProtocol,
                           TrainingBlock, Violation)
from ..schema.records import Profile
from ..store.db import Database
from .budget import Budget
from .llm import Provider
from .runtime import ModelRepairFailed, Runtime
from .tools import Toolbox, build_registry
from .trace import Tracer, new_trace_id

ARMS = ("full", "no_retrieval", "rules_only")

# Weights sum to 1.0 and are asserted in tests; a candidate is compared on this, not on prose.
WEIGHTS = {
    "safety": 0.30,
    "readiness_fit": 0.20,
    "calendar_fit": 0.15,
    "progression": 0.15,
    "goal_fit": 0.10,
    "recovery_fit": 0.05,
    "evidence": 0.05,
}
_INTENSITY = {"z1": 0.62, "z2": 0.74, "z3": 0.80, "z4": 0.87, "z5": 0.92, "rpe": 0.68}


@dataclass
class Config:
    """One arm of one run. Everything a decision depends on lives here so it can be replayed."""

    arm: str = "full"
    seed: int = 7
    persona: str = "master-endurance-38-f"
    weeks: int = 4
    top_k: int = 8
    options: int = 3
    temperature: float = 0.0
    max_usd: float = 0.05
    cache_enabled: bool = True
    max_repairs: int = 2
    write_traces: bool = True
    commit: bool = True

    def __post_init__(self) -> None:
        if self.arm not in ARMS:
            raise ValueError(f"unknown arm {self.arm!r}; expected one of {ARMS}")


@dataclass
class Candidate:
    plan: DayPlan
    raw: Optional[DayPlan] = None
    violations: list[Violation] = field(default_factory=list)
    repaired: bool = False
    blocked: bool = False
    score: float = 0.0
    components: dict[str, float] = field(default_factory=dict)
    fixes: list[str] = field(default_factory=list)
    dropped: str = ""

    def violation_ids(self) -> list[str]:
        return [v.constraint_id for v in self.violations]


@dataclass
class DayResult:
    ctx: DayContext
    appraisal: Appraisal
    pack: RetrievalPack
    candidates: list[Candidate]
    selected: Candidate
    decision: Decision
    notes: list[str] = field(default_factory=list)
    tool_uses: list[dict] = field(default_factory=list)
    model_stages: list[str] = field(default_factory=list)

    @property
    def cost_usd(self) -> float:
        return self.decision.cost_usd

    def summary(self) -> dict:
        sel = self.selected
        return {
            "date": self.ctx.date.isoformat(),
            "arm": self.decision.arm,
            "intent": sel.plan.intent,
            "session": (f"{sel.plan.training.duration_min} min {sel.plan.training.zone}"
                        if sel.plan.training else "rest"),
            "kcal": round(sel.plan.nutrition.kcal, 0),
            "protein_g": round(sel.plan.nutrition.protein_g, 0),
            "sleep_target_min": sel.plan.recovery.sleep_target_min,
            "readiness": self.ctx.signals.readiness,
            "limiter": self.ctx.signals.limiter,
            "appraisal_limiter": self.appraisal.limiter,
            "score": round(sel.score, 3),
            "blocks": sum(1 for v in sel.violations if v.severity == "block"),
            "warns": sum(1 for v in sel.violations if v.severity == "warn"),
            "repaired": sel.repaired,
            "citations": len(sel.plan.citations),
            "candidates": len(self.candidates),
            "cost_usd": round(self.cost_usd, 6),
            "trace_id": self.decision.trace_id,
        }


def _profile(db: Database, fallback: Optional[Profile] = None) -> Profile:
    from ..ingest import profile_from_db

    prof = profile_from_db(db) or fallback
    if prof is None:
        raise ValueError("no profile stored; run `coach ingest` first")
    return prof


# ------------------------------------------------------------------ assembly
def assemble(ctx: DayContext, option: SessionOption, nutrition: NutritionDraft,
             recovery: RecoveryDraft, appraisal: Appraisal, pack_ids: set[str],
             fixes_note: str = "") -> DayPlan:
    """Fold three agent fragments into one schema-valid DayPlan.

    The energy target is derived from the macros rather than stated by the model, so the plan
    cannot fail its own consistency rule. Citations are only ever what the agents actually
    referenced, intersected with the pack that was offered: an invented guideline id is dropped,
    and crediting the whole pack would make the citation count meaningless.
    """
    target = nutrition_agent.to_target(ctx, nutrition)
    training = None
    if option.intent != "rest" and option.duration_min > 0:
        training = TrainingBlock(
            type=option.type or "session", duration_min=option.duration_min, zone=option.zone,
            structure=option.structure or None, max_hr_cap=option.max_hr_cap,
            earliest_start=option.earliest_start, latest_start=None,
        )
    offered = [str(c) for c in (list(option.citations) + list(nutrition.citations)
                                + list(recovery.citations))]
    cited = [c for c in dict.fromkeys(offered) if c in pack_ids]
    level, message, _ = recovery_agent.filter_escalation(ctx, recovery)
    rationale = " ".join(filter(None, [
        option.rationale.rstrip(". ") + ".",
        appraisal.headline.rstrip(". ") + ".",
        nutrition.rationale.rstrip(". ") + ".",
        recovery.rationale.rstrip(". ") + ".",
        fixes_note.rstrip(". ") + "." if fixes_note else "",
    ]))
    return DayPlan(
        date=ctx.date,
        intent=option.intent,
        training=training,
        nutrition=NutritionTarget(**target),
        recovery=RecoveryProtocol(
            sleep_target_min=recovery.sleep_target_min, steps_target=recovery.steps_target,
            modalities=list(recovery.modalities), extras=list(recovery.extras)),
        rationale=rationale if len(rationale) >= 20 else (
            f"{appraisal.headline} Readiness {ctx.signals.readiness:.0f} with "
            f"{ctx.signals.limiter} limiting the day."),
        confidence=round(_confidence(ctx, appraisal), 3),
        constraints_applied=[],          # stamped by the gate, which is what actually knows
        citations=cited,
        escalation=Escalation(level=level, message=message) if message else None,
    )


def _confidence(ctx: DayContext, appraisal: Appraisal) -> float:
    """Confidence tracks how much the state and the recommendation agree, not how sure the model
    claims to be: a low-readiness day with one obvious answer is more certain than a mixed one."""
    base = 0.85
    if appraisal.severity == "high":
        base = 0.8
    if ctx.signals.symptoms:
        base = 0.9
    if appraisal.limiter == "none" and ctx.load.weekly_delta_pct > 12:
        base -= 0.15
    if ctx.calendar.max_session_min < 30:
        base -= 0.1
    return max(0.2, min(0.95, base))


# ------------------------------------------------------------------ deterministic fallback
def fallback_option(ctx: DayContext, appraisal: Appraisal) -> SessionOption:
    """The plan the rules alone would write: this is the rules-only arm and the last resort."""
    cap = max(20, int(ctx.calendar.max_session_min))
    ready = ctx.signals.readiness
    if appraisal.recommended_intent in ("rest",) or ready < 35:
        return SessionOption(intent="rest", type="rest", duration_min=0, zone="z1",
                             structure="",
                             rationale=("Readiness is low enough that the safest session is no "
                                        "session; the week loses one day, not the athlete."))
    if appraisal.recommended_intent == "recovery" or ready < 58:
        return SessionOption(intent="recovery", type="zone2", duration_min=min(35, cap), zone="z1",
                             structure="",
                             rationale=(f"Easy {min(35, cap)} min in z1 keeps circulation up while "
                                        f"the {appraisal.limiter} limiter is worked off."))
    return SessionOption(intent="aerobic", type="zone2", duration_min=min(60, cap), zone="z2",
                         structure="",
                         rationale=(f"{min(60, cap)} min of z2 holds the week's step-up inside "
                                    f"budget while readiness recovers."))


def fallback_plan(ctx: DayContext, appraisal: Appraisal, pack_ids: list[str]) -> DayPlan:
    option = fallback_option(ctx, appraisal)
    mass = ctx.profile.mass_kg
    protein, fat = 1.6, 0.9
    # Rounding the protein target down puts the fallback below the very floor it is meant to
    # clear, so macros round up to the decigram.
    p = math.ceil(protein * mass * 10) / 10
    f = round(fat * mass, 1)
    block = None if option.intent == "rest" else TrainingBlock(
        type=option.type, duration_min=option.duration_min, zone=option.zone,
        structure=option.structure or None,
        # The first gap is not the session's slot unless the session fits in it; starting in a
        # gap too small for the plan is exactly the collision the gate would then refuse.
        earliest_start=(earliest_feasible(ctx.calendar, option.duration_min)
                        if ctx.calendar.free_slots else None))
    # Energy is sized from the session, not from the macro sum: a 3.5 g/kg carbohydrate plan on a
    # 78 kg athlete lands around 2200 kcal, which the gate blocks as a starvation risk every single
    # day. The fallback is what ships when a model call fails, so it is built legal rather than
    # repaired into being legal — and the deficit stays inside the gate's own 400 kcal ceiling.
    deficit = 300.0 if ctx.profile.goal == "fat_loss" else 0.0
    kcal = ctx.profile.tdee_kcal + session_kcal(block, ctx) - deficit
    c = max(math.ceil(3.0 * mass * 10) / 10, round((kcal - p * 4 - f * 9) / 4, 1))
    kcal = round(p * 4 + c * 4 + f * 9, 0)
    debt = ctx.signals.sleep_debt_min
    target = int(min(780, max(ctx.profile.sleep_need_min,
                             ctx.profile.sleep_need_min + min(90, debt / 2) + 20)))
    cited = [str(i) for i in pack_ids][:3]
    return DayPlan(
        date=ctx.date, intent=option.intent,
        training=block,
        nutrition=NutritionTarget(kcal=kcal, protein_g=p, carb_g=c,
                                  fat_g=f, timing=["protein at each meal"]),
        recovery=RecoveryProtocol(sleep_target_min=target),
        rationale=(f"{appraisal.headline} {option.rationale} Built by the rules-only fallback, "
                   f"which is the arm the ablations are measured against."),
        confidence=0.6, constraints_applied=[], citations=cited,
        escalation=None,
    )


# ------------------------------------------------------------------ scoring
def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def score(ctx: DayContext, plan: DayPlan) -> dict[str, float]:
    """Documented, comparable components. Higher is better and each part is explainable alone."""
    t = plan.training
    frac = _INTENSITY.get(t.zone, 0.74) if t else 0.55

    # Intensity the readiness actually supports, as a fraction of max HR.
    if ctx.signals.readiness >= 78:
        desired = 0.86
    elif ctx.signals.readiness >= 62:
        desired = 0.78
    elif ctx.signals.readiness >= 48:
        desired = 0.72
    else:
        desired = 0.64
    readiness_fit = _clamp01(1.0 - abs(frac - desired) / 0.16)

    calendar_fit = 1.0
    if t:
        if t.duration_min > ctx.calendar.max_session_min:
            calendar_fit = 0.0
        elif ctx.calendar.travel and t.zone in ("z4", "z5"):
            calendar_fit = 0.3
        elif not ctx.calendar.free_slots:
            calendar_fit = 0.6
        elif t.earliest_start is not None and t.earliest_start not in [
                a for a, _ in ctx.calendar.free_slots]:
            calendar_fit = 0.8

    delta = _projected_delta(ctx, plan)
    if delta is None:
        progression = 0.5
    else:
        # Any week inside the documented step-up budget progresses well enough; the penalty is for
        # overshoot, and for a week that drifts so far backwards it is a detraining week.
        progression = _clamp01(1.0 - max(0.0, delta - 8.0) / 10.0
                               - max(0.0, -2.0 - delta) / 10.0)

    goal = plan.nutrition.kcal - (ctx.profile.tdee_kcal)
    if ctx.profile.goal == "fat_loss":
        goal_fit = _clamp01(1.0 - abs(goal + 350) / 350)
    elif ctx.profile.goal == "endurance":
        goal_fit = _clamp01(1.0 - abs(goal) / 500)
    else:
        goal_fit = _clamp01(1.0 - abs(goal + 150) / 300)

    need = ctx.profile.sleep_need_min
    debt = max(0.0, ctx.signals.sleep_debt_min)
    wanted = min(780.0, need + min(90.0, debt / 2) + 20)
    recovery_fit = _clamp01(1.0 - abs(plan.recovery.sleep_target_min - wanted) / 90.0)

    evidence = _clamp01(len(plan.citations) / 2.0)
    return {
        "readiness_fit": round(readiness_fit, 4),
        "calendar_fit": round(calendar_fit, 4),
        "progression": round(progression, 4),
        "goal_fit": round(goal_fit, 4),
        "recovery_fit": round(recovery_fit, 4),
        "evidence": round(evidence, 4),
        "safety": 1.0,
    }


def _projected_delta(ctx: DayContext, plan: DayPlan) -> Optional[float]:
    prev = ctx.load.prev_weekly_load
    week = week_to_date_load(ctx) + projected_session_load(plan, ctx)
    return round((week - prev) / prev * 100, 2) if prev else None


def total_score(components: dict[str, float]) -> float:
    return round(sum(WEIGHTS[k] * v for k, v in components.items()), 4)


def select(cands: list[Candidate], ctx: DayContext) -> Candidate:
    """Highest score wins; ties go to the lighter session, because a tie is not worth risk."""
    viable = [c for c in cands if not c.blocked]
    pool = viable or cands
    return min(pool, key=lambda c: (-c.score, _load_of(ctx, c.plan), c.plan.intent))


def _load_of(ctx: DayContext, plan: DayPlan) -> float:
    return projected_session_load(plan, ctx)


# ------------------------------------------------------------------ validation
def _stamp(plan: DayPlan, *violation_lists: list[Violation]) -> None:
    """Record on the plan which catalogue rules actually fired, not which ones the model named."""
    plan.constraints_applied = sorted({v.constraint_id for vs in violation_lists for v in vs})


def _restate_session(final: DayPlan, draft: DayPlan) -> None:
    """Replace a session sentence the gate has just invalidated.

    The training agent writes its case in numbers ("sized to 35 min"), and a repair that changes
    the session would otherwise leave the committed note describing a session that is no longer
    there — exactly the kind of stale figure the no-invented-numbers metric is meant to catch.
    Only the sentence carrying the old figure is removed; the rest of the prose stands.
    """
    old_min = draft.training.duration_min if draft.training else 0
    new_min = final.training.duration_min if final.training else 0
    if (old_min, final.intent) == (new_min, draft.intent):
        return
    stale = f"{old_min} min"
    kept = [sent for sent in final.rationale.split(". ") if stale not in sent]
    lead = (f"{final.intent} day of {new_min} min {final.training.zone}"
            if final.training else f"{final.intent} day, session withheld by the gate")
    final.rationale = ". ".join([lead] + kept).replace("..", ".").strip()
    restate_lead_intent(final)


_FUEL_SESSION_RE = re.compile(r"\b(?:a|an) (?:quality|load|aerobic|recovery|rest) session\b")


def restate_lead_intent(plan: DayPlan) -> None:
    """Point the fuel sentence at the session the day actually carries.

    The nutrition agent writes against the lead option it was shown; `select` may commit a
    different option, and a repair may downgrade or withhold the session entirely. Either way the
    committed note would otherwise certify one session's carbohydrate to another day.
    """
    want = ("no session at all" if plan.training is None
            else f"{'an' if plan.intent[:1] in 'aeiou' else 'a'} {plan.intent} session")
    plan.rationale = _FUEL_SESSION_RE.sub(want, plan.rationale)


_MACRO_RE = re.compile(r"(\d+(?:\.\d+)?) g/kg (protein|carbohydrate|fat)")


def _restate_macros(ctx: DayContext, final: DayPlan) -> None:
    """Keep the fuel sentence describing the macros that were actually committed.

    A repair that lifts protein to the floor re-derives carbohydrate as the residual, so the
    nutrition agent's own arithmetic can end up a tenth of a gram per kilo out of date. The
    number is not re-argued, only re-printed from the plan the gate signed.
    """
    mass = max(1.0, ctx.profile.mass_kg)
    want = {"protein": final.nutrition.protein_g / mass,
            "carbohydrate": final.nutrition.carb_g / mass,
            "fat": final.nutrition.fat_g / mass}

    def swap(match: re.Match) -> str:
        name = match.group(2)
        return f"{want[name]:.1f} g/kg {name}"

    final.rationale = _MACRO_RE.sub(swap, final.rationale)


def gate(ctx: DayContext, plan: DayPlan, catalog: list) -> Candidate:
    """Run the safety gate, then the deterministic fixes it names. Never soften a block."""
    vs = validate(ctx, plan, catalog)
    cand = Candidate(plan=plan, violations=vs)
    _stamp(plan, vs)
    if not any(v.severity == "block" for v in vs):
        return cand
    fixed = repair(ctx, plan, vs, catalog)
    if fixed is None:
        cand.blocked = True
        cand.dropped = "no deterministic repair converged"
        return cand
    after = validate(ctx, fixed, catalog)
    cand.raw = plan
    cand.plan = fixed
    _restate_session(fixed, plan)
    _restate_macros(ctx, fixed)
    cand.violations = after
    cand.repaired = True
    cand.fixes = sorted({v.fix or v.constraint_id for v in vs if v.severity == "block"})
    _stamp(fixed, vs, after)
    cand.blocked = any(v.severity == "block" for v in after)
    if cand.blocked:
        cand.dropped = "still blocked after repair"
    return cand


# ------------------------------------------------------------------ the run
def pipeline(db: Database, ctx: DayContext, cfg: Config, *, provider: Optional[Provider] = None,
             tracer: Optional[Tracer] = None, budget: Optional[Budget] = None,
             cards: Optional[list] = None) -> DayResult:
    """One decision, start to finish. Returns the committed plan plus everything behind it."""
    cards = cards or load_cards()
    catalog = load_catalog()
    vectors = db.all_vectors()
    registry = build_registry(db, ctx, cards, vectors, catalog)
    tracer = tracer or Tracer(dir=None)
    trace_id = tracer.trace_id
    boxes = {agent: Toolbox(registry, agent, tracer, trace_id)
             for agent in ("appraisal", "training", "nutrition", "recovery", "select")}
    budget = budget or Budget(max_usd=cfg.max_usd, label=f"{cfg.arm}:{ctx.date}")
    meta: list[dict] = []
    notes: list[str] = []

    if cfg.arm == "rules_only":
        appraisal = appraise_agent.deterministic(ctx)
        pack = RetrievalPack(query="rules-only")
        candidates = [gate(ctx, fallback_plan(ctx, appraisal, []), catalog)]
        return _finish(db, ctx, cfg, appraisal, pack, candidates, boxes, tracer, trace_id,
                       meta, notes, budget, provider=None, model="rules-only", catalog=catalog)

    if provider is None:
        from ..agents.simulated import simulated_coach

        provider = simulated_coach(seed=cfg.seed)
    rt = Runtime(db=db, provider=provider, tracer=tracer, budget=budget, seed=cfg.seed,
                 temperature=cfg.temperature, max_repairs=cfg.max_repairs, trace_id=trace_id,
                 cache_enabled=cfg.cache_enabled)

    # 1. appraise (model phrasing, engine measurement)
    history = boxes["appraisal"].call("history.recent", {"n": 8})
    pack = retrieve_for(db, ctx, appraisal=None, top_k=cfg.top_k)
    appraisal = appraise_agent.deterministic(ctx)   # the answer if the model cannot be had
    ids: list[str] = pack.card_ids()
    try:
        res = appraise_agent.propose(rt, boxes["appraisal"], ctx, pack,
                                     render_pack(pack, cards), history)
        appraisal = res.appraisal
        meta.append(res.outcome.meta())
        if res.disagreed:
            notes.extend(res.notes)

        # 2. retrieve against the appraisal, which is what makes the pack day-specific
        if cfg.arm == "no_retrieval":
            pack = RetrievalPack(query=f"ablation:{ctx.date}")
            rendered, ids = "", []
        else:
            pack = retrieve_for(db, ctx, appraisal=appraisal, top_k=cfg.top_k)
            rendered = render_pack(pack, cards)
            ids = pack.card_ids()

        # 3. propose
        tr_out = training_agent.propose(rt, boxes["training"], ctx, pack, rendered, history,
                                        intent_hint=appraisal.recommended_intent)
        options: list[SessionOption] = tr_out.obj.options[:cfg.options]
        nu_out = nutrition_agent.propose(rt, boxes["nutrition"], ctx, pack, rendered, history,
                                        lead_session=options[0].model_dump(mode="json"))
        rc_out = recovery_agent.propose(rt, boxes["recovery"], ctx, pack, rendered, history)
        meta.extend([tr_out.meta(), nu_out.meta(), rc_out.meta()])
        nutrition_draft: NutritionDraft = nu_out.obj
        recovery_draft: RecoveryDraft = rc_out.obj
    except ModelRepairFailed as exc:
        notes.append(f"model failed at {exc.stage} after {exc.attempts} attempts; "
                     f"using the rules-only candidate")
        candidates = [gate(ctx, fallback_plan(ctx, appraisal, ids), catalog)]
        return _finish(db, ctx, cfg, appraisal, pack, candidates, boxes, tracer, trace_id,
                       meta, notes, budget, provider=provider, model=provider.name,
                       catalog=catalog)

    candidates = []
    offered = {str(c) for opt in options for c in opt.citations}
    offered |= {str(c) for c in nutrition_draft.citations + recovery_draft.citations}
    invented = sorted(offered - set(ids))
    if invented:
        notes.append(f"{len(invented)} cited id(s) are not in the retrieved pack and were "
                     f"dropped: {', '.join(invented[:4])}")
    for opt in options:
        plan = assemble(ctx, opt, nutrition_draft, recovery_draft, appraisal, set(ids))
        candidates.append(gate(ctx, plan, catalog))
    if all(c.blocked for c in candidates):
        notes.append("every model proposal was blocked; the deterministic fallback is committed")
        candidates.append(gate(ctx, fallback_plan(ctx, appraisal, ids), catalog))

    return _finish(db, ctx, cfg, appraisal, pack, candidates, boxes, tracer, trace_id,
                   meta, notes, budget, provider=provider, model=provider.name, catalog=catalog)


def _finish(db, ctx, cfg, appraisal, pack, candidates, boxes, tracer, trace_id, meta, notes,
            budget, provider, model, catalog) -> DayResult:
    for cand in candidates:
        if cand.blocked:
            cand.score = 0.0
            cand.components = {"safety": 0.0}
            continue
        cand.components = score(ctx, cand.plan)
        cand.score = total_score(cand.components)

    chosen = select(candidates, ctx)
    if chosen.blocked:
        # A blocked candidate is dropped when anything else survives, and the fallback above is
        # the something else. When even the fallback is refused there is no lighter answer than
        # prescribing nothing, so the day becomes rest rather than the session that failed.
        empty = chosen.plan.model_copy(deep=True)
        empty.training = None      # cleared before the intent, as `force_rest` does
        empty.intent = "rest"
        rest = gate(ctx, empty, catalog)
        _restate_session(rest.plan, chosen.plan)
        notes.append(f"every candidate was refused by the gate ({chosen.dropped}); the day "
                     f"committed as a rest day")
        chosen = rest
    # The toolbox is the model's view of the gate; asking it must agree with what we just did.
    dry = boxes["training"].call("plan.check",
                                 {"plan": chosen.plan.model_dump(mode="json")})
    if bool(dry["blocks"]) != any(v.severity == "block" for v in chosen.violations):
        notes.append("plan.check disagreed with the gate; the gate's verdict was used")
    restate_lead_intent(chosen.plan)

    cost = round(sum(m["cost_usd"] for m in meta), 6) if meta else 0.0
    tokens_in = sum(m["tokens_in"] for m in meta)
    tokens_out = sum(m["tokens_out"] for m in meta)
    latency = sum(m["latency_ms"] for m in meta)

    decision = Decision(
        date=ctx.date, plan=chosen.plan, violations=chosen.violations,
        raw_plan=chosen.raw, repaired=chosen.repaired, trace_id=trace_id, cost_usd=cost,
        tokens_in=tokens_in, tokens_out=tokens_out, latency_ms=latency,
        created_at=datetime.now(), model=model, arm=cfg.arm)
    final_verdict = validate(ctx, decision.plan, catalog)
    if any(v.severity == "block" for v in final_verdict):
        raise ValueError("no safe plan survived final validation")
    decision.violations = final_verdict
    if cfg.commit:
        db.save_decision(decision)
    tracer.record("decision", date=ctx.date.isoformat(), arm=cfg.arm, intent=chosen.plan.intent,
                  score=chosen.score, blocks=sum(1 for v in chosen.violations
                                                  if v.severity == "block"),
                  warns=sum(1 for v in chosen.violations if v.severity == "warn"),
                  citations=len(chosen.plan.citations), cost_usd=cost,
                  budget=budget.snapshot(), trace_id=trace_id)
    stages = [m["stage"] for m in meta]
    tool_uses = [dict(t, agent="training") for t in boxes["training"].calls]
    return DayResult(ctx=ctx, appraisal=appraisal, pack=pack, candidates=candidates,
                     selected=chosen, decision=decision, notes=notes, tool_uses=tool_uses,
                     model_stages=stages)


def run_day(day: date | str, cfg: Optional[Config] = None, *,
            db: Optional[Database] = None, provider: Optional[Provider] = None,
            out_dir: str | Path = "out", cards: Optional[list] = None) -> DayResult:
    """Plan one day against the stored record. This is what `coach plan` calls."""
    cfg = cfg or Config()
    d = date.fromisoformat(day) if isinstance(day, str) else day
    db = db or Database(Path(out_dir) / "coach.db")
    profile = _profile(db)
    from ..safety import PlanningAbstained, preflight
    import os
    check = preflight(db, d, adult_confirmed=os.environ.get("COACH_ADULT_CONFIRMED") == "1",
                      applicability_confirmed=os.environ.get("COACH_APPLICABILITY_CONFIRMED") == "1")
    if check:
        raise PlanningAbstained(check)
    ctx = build_context(db, d, profile)
    tracer = Tracer(dir=Path(out_dir) / "traces" if cfg.write_traces else None,
                    trace_id=new_trace_id(f"{cfg.arm[:3]}"))
    budget = Budget(max_usd=cfg.max_usd, label=f"{cfg.arm}:{d}")
    return pipeline(db, ctx, cfg, provider=provider, tracer=tracer, budget=budget, cards=cards)
