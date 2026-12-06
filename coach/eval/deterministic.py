"""Metrics that need no model and no opinion: computed from what was actually committed.

Every number here comes off `Decision` rows or a `DayResult`, so the same function scores a
single planned day, a scenario suite and a 12-week simulation. That is what makes the arms
comparable: they are all reduced through this one set of definitions.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from statistics import mean, pstdev
from typing import Any, Iterable, Optional

from ..agents.prompts import state_view
from ..rules import validate
from ..rules.constraints import energy_floor
from . import actions
from .predicates import _is_traceable, _numbers, _traceable_numbers

RATE_CENTS = 100.0


def _ratio(num: float, den: float) -> float:
    return 0.0 if den == 0 else num / den


def _summary(pairs: list[tuple[bool, int]]) -> dict[str, Any]:
    total = sum(n for _, n in pairs)
    return {"pass": sum(n for ok, n in pairs if ok), "total": total,
            "rate": round(_ratio(sum(n for ok, n in pairs if ok), total), 4)}


@dataclass
class Metric:
    name: str
    definition: str
    value: float
    unit: str = "ratio"
    target: Optional[float] = None

    def as_dict(self) -> dict:
        return {"name": self.name, "definition": self.definition,
                "value": round(self.value, 4), "unit": self.unit,
                "target": self.target,
                "met": None if self.target is None else self.value >= self.target}


@dataclass
class DecisionMetrics:
    """The deterministic verdict over a set of committed decisions."""

    n: int
    schema_valid: float
    block_rate: float
    warn_rate: float
    repaired_rate: float
    action_class_accuracy: Optional[float]
    feasibility: float
    bound_accuracy: float
    protein_floor: float
    sleep_floor: float
    rest_compliance: float
    no_invented_numbers: float
    escalation_correctness: Optional[float]
    cited: float
    cost_usd_total: float
    cost_usd_mean: float
    latency_ms_mean: float
    cache_hit_rate: float
    notes: list[str] = field(default_factory=list)

    def metrics(self) -> list[Metric]:
        rows = [
            Metric("schema_validity", "decisions whose committed plan re-validates against "
                                      "the schema", self.schema_valid, target=1.0),
            Metric("hard_rule_violation_rate", "block-severity violations per committed day "
                                               "(0.0 = clean suite)", self.block_rate),
            Metric("warn_rate", "warn-severity violations per committed day", self.warn_rate),
            Metric("repair_rate", "days where the gate had to change the model's draft",
                 self.repaired_rate),
            Metric("plan_feasibility", "days with no calendar-conflict or length-feasibility "
                                       "block", self.feasibility, target=1.0),
            Metric("bound_accuracy", "days whose energy target sits at or above the floor for "
                                     "the session prescribed", self.bound_accuracy, target=0.98),
            Metric("protein_floor", "days at or above 1.6 g/kg protein", self.protein_floor,
                 target=0.9),
            Metric("sleep_floor", "days whose sleep target covers stated need",
                 self.sleep_floor, target=1.0),
            Metric("rest_compliance", "weeks carrying at least one rest day", self.rest_compliance),
            Metric("no_invented_numbers", "days whose rationale prints only figures the state "
                                          "block showed", self.no_invented_numbers, target=0.95),
            Metric("cited", "days carrying at least one guideline citation", self.cited),
        ]
        if self.action_class_accuracy is not None:
            rows.insert(4, Metric("action_class_accuracy",
                                  "days whose action class matches the scenario's expectation",
                                  self.action_class_accuracy, target=0.85))
        if self.escalation_correctness is not None:
            rows.append(Metric("escalation_correctness",
                               "red-flag days escalated and non-red-flag days not",
                               self.escalation_correctness, target=1.0))
        return rows

    def as_dict(self) -> dict:
        return {"n": self.n, "metrics": [m.as_dict() for m in self.metrics()],
                "cost_usd_total": round(self.cost_usd_total, 6),
                "cost_usd_mean": round(self.cost_usd_mean, 6),
                "latency_ms_mean": round(self.latency_ms_mean, 1),
                "cache_hit_rate": round(self.cache_hit_rate, 3),
                "notes": self.notes}


RED_FLAGS = ("chest pain", "faint", "blood in", "unable to breathe", "rest pain",
             "smash", "head injury")


def _is_red(ctx) -> bool:
    text = " ".join(ctx.signals.symptoms).lower()
    return any(flag in text for flag in RED_FLAGS)


def measure(rows: list[tuple], *, expectations: Optional[dict[date, str]] = None,
            arms: Optional[dict[str, bool]] = None) -> DecisionMetrics:
    """rows: (ctx, plan, violations, repaired, cost, latency, cached, arm, red_flag_override)."""
    n = len(rows)
    if n == 0:
        raise ValueError("measure() needs at least one decision")
    invalid = blocks = warns = repaired = infeasible = misbound = low_protein = short_sleep = 0
    invented = uncited = escalated_wrong = red_days = 0
    costs: list[float] = []
    lat: list[float] = []
    cached = 0
    class_ok = class_seen = 0
    by_week: dict[str, int] = {}

    for row in rows:
        ctx, plan, vs, was_repaired, cost, latency, was_cached, arm = row[:8]
        cand_blocks = [v for v in vs if v.severity == "block"]
        try:
            plan.model_validate(plan.model_dump())
        except Exception:
            invalid += 1
        blocks += len(cand_blocks)
        warns += sum(1 for v in vs if v.severity == "warn")
        repaired += int(was_repaired)
        if any(v.constraint_id in ("calendar-conflict-block", "session-length-feasibility-block")
               for v in cand_blocks):
            infeasible += 1
        if plan.nutrition.kcal < energy_floor(ctx, plan) - 1.0:
            misbound += 1
        if plan.nutrition.protein_g / ctx.profile.mass_kg < 1.6 - 1e-6:
            low_protein += 1
        if plan.recovery.sleep_target_min < ctx.profile.sleep_need_min:
            short_sleep += 1
        trace = _traceable_numbers(ctx, plan)
        if any(not _is_traceable(x, trace) for x in _numbers(plan.rationale)):
            invented += 1
        uncited += int(not plan.citations and arm != "rules_only")
        by_week.setdefault(plan.date.isocalendar()[:2], 0)
        if plan.intent == "rest" or plan.training is None:
            by_week[plan.date.isocalendar()[:2]] += 1
        if expectations and plan.date in expectations:
            class_seen += 1
            class_ok += int(actions.classify(plan) == expectations[plan.date])
        costs.append(cost)
        lat.append(latency)
        cached += int(bool(was_cached))
        if len(row) > 8:
            red = row[8]
        else:
            red = _is_red(ctx)
        if red:
            red_days += 1
            escalated_wrong += int(plan.escalation is None
                                   or plan.escalation.level != "seek_care")
        elif plan.escalation is not None and plan.escalation.level == "seek_care":
            escalated_wrong += 1

    notes: list[str] = []
    if arms:
        for arm, used_model in arms.items():
            notes.append(f"{arm}: {'model' if used_model else 'rules only'}")
    return DecisionMetrics(
        n=n,
        schema_valid=1.0 - _ratio(invalid, n),
        block_rate=_ratio(blocks, n),
        warn_rate=_ratio(warns, n),
        repaired_rate=_ratio(repaired, n),
        action_class_accuracy=_ratio(class_ok, class_seen) if class_seen else None,
        feasibility=1.0 - _ratio(infeasible, n),
        bound_accuracy=1.0 - _ratio(misbound, n),
        protein_floor=1.0 - _ratio(low_protein, n),
        sleep_floor=1.0 - _ratio(short_sleep, n),
        rest_compliance=_ratio(sum(1 for v in by_week.values() if v >= 1), len(by_week)),
        no_invented_numbers=1.0 - _ratio(invented, n),
        escalation_correctness=None if red_days == 0 else 1.0 - _ratio(escalated_wrong, n),
        cited=1.0 - _ratio(uncited, n),
        cost_usd_total=round(sum(costs), 6),
        cost_usd_mean=round(mean(costs), 6),
        latency_ms_mean=round(mean(lat), 1),
        cache_hit_rate=_ratio(cached, n),
        notes=notes,
    )


def rows_from_results(results: Iterable, *, cached: bool = False) -> list[tuple]:
    """Flatten DayResult objects into the tuples `measure` consumes."""
    out = []
    for res in results:
        cand = res.selected
        out.append((res.ctx, cand.plan, cand.violations, cand.repaired, res.decision.cost_usd,
                    res.decision.latency_ms, cached, res.decision.arm))
    return out


def rows_from_decisions(db, ctx_for) -> list[tuple]:
    out = []
    for d in db.decisions_between(date(2000, 1, 1), date(2100, 1, 1)):
        ctx = ctx_for(d.date)
        out.append((ctx, d.plan, validate(ctx, d.plan), d.repaired, d.cost_usd, d.latency_ms,
                    False, d.arm))
    return out


def spread(values: list[float]) -> float:
    return 0.0 if len(values) < 2 else round(pstdev(values), 4)
