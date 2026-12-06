"""Typed tools with per-agent namespaces.

The model never computes a number itself: it asks for one. Every tool here wraps code that is
already tested in `features`, `rules` and `retrieve`, so a wrong answer is a bug in a unit, not a
hallucination. Namespaces are the isolation boundary — the nutrition agent cannot call a tool
that only makes sense for training, and asking for one is a recorded error rather than a pass.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any, Callable, Optional

from ..features.calendar_load import window_for
from ..features.readiness import limiter_for, readiness_score
from ..retrieve.hybrid import search
from ..rules.engine import validate
from ..schema.plan import DayPlan
from ..schema.context import DayContext
from ..store.db import Database
from .trace import Tracer

_TYPE_OK = {
    "string": str, "number": (int, float), "integer": int, "boolean": bool,
    "array": list, "object": dict,
}


class ToolError(RuntimeError):
    pass


class UnknownTool(ToolError):
    pass


class DisallowedTool(ToolError):
    """Raised when an agent asks for a tool outside its namespace — a hard refusal."""


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable[..., Any]
    params: dict = field(default_factory=dict)  # JSON-schema fragment: {name: {type, description}}
    required: tuple[str, ...] = ()
    agents: tuple[str, ...] = ("appraisal", "training", "nutrition", "recovery", "select")

    def schema(self) -> dict:
        return {
            "type": "object",
            "properties": {k: dict(v) for k, v in self.params.items()},
            "required": list(self.required),
            "additionalProperties": False,
        }

    def spec(self) -> dict:
        return {"type": "function", "function": {"name": self.name,
                                                 "description": self.description,
                                                 "parameters": self.schema()}}

    def check(self, args: dict) -> dict:
        if not isinstance(args, dict):
            raise ToolError(f"{self.name}: arguments must be an object")
        allowed = set(self.params)
        extra = set(args) - allowed
        if extra:
            raise ToolError(f"{self.name}: unknown parameter(s) {sorted(extra)}")
        missing = [r for r in self.required if r not in args or args[r] is None]
        if missing:
            raise ToolError(f"{self.name}: missing required parameter(s) {missing}")
        for key, value in args.items():
            expected = self.params.get(key, {}).get("type")
            if expected is None:
                continue
            ok = _TYPE_OK.get(expected)
            if ok is None:
                raise ToolError(f"{self.name}: bad type spec {expected!r}")
            if expected == "integer" and isinstance(value, bool):
                raise ToolError(f"{self.name}.{key}: expected integer")
            if not isinstance(value, ok):
                raise ToolError(f"{self.name}.{key}: expected {expected}, got {type(value).__name__}")
        return {k: self.params[k] for k in args}


def _day(default: date) -> dict:
    return {"type": "string", "description": "ISO date, defaults to the decision day"}


def build_registry(db: Database, ctx: DayContext, cards: list, vectors: dict,
                   catalog: Optional[list] = None) -> dict[str, Tool]:
    """Bind tools to one (db, context) pair so the model sees a state it cannot corrupt."""
    from ..features import build_context, penalties_for
    from ..ingest import profile_from_db
    from ..retrieve.cards import cards_by_id
    from ..rules.constraints import ZONE_HR, projected_session_kcal
    from ..rules.engine import projected_session_load, week_to_date_load

    by_id = cards_by_id(cards)

    def _date(value: Optional[str]) -> date:
        return date.fromisoformat(value) if value else ctx.date

    def state_detail(day: Optional[str] = None) -> dict:
        d = _date(day)
        other = d != ctx.date
        if other:  # recompute a different day's state from the store, never mutate this one
            fresh = build_context(db, d, profile_from_db(db) or ctx.profile)
            s, l, c, n = fresh.signals, fresh.load, fresh.calendar, fresh.nutrition_state
            profile = fresh.profile
        else:
            s, l, c, n, profile = ctx.signals, ctx.load, ctx.calendar, ctx.nutrition_state, ctx.profile
        return {
            "date": d.isoformat(),
            "describe": (ctx if not other else fresh).describe(),
            "readiness": s.readiness,
            "limiter": s.limiter,
            "limiter_reason": s.limiter_reason,
            "acwr": round(l.acwr, 3),
            "weekly_load": round(l.weekly_load, 1),
            "prev_weekly_load": round(l.prev_weekly_load, 1),
            "weekly_delta_pct": round(l.weekly_delta_pct, 2),
            "monotony": round(l.monotony, 2),
            "sleep_debt_min": round(s.sleep_debt_min, 0),
            "hrv_delta_sd": round(s.hrv_delta_sd, 2),
            "rhr_delta_bpm": round(s.rhr_delta_bpm, 1),
            "max_session_min": c.max_session_min,
            "travel": c.travel,
            "goal": profile.goal,
        }

    def readiness_detail() -> dict:
        p = penalties_for(ctx)
        limiter, reason = limiter_for(p)
        return {"penalties": {k: round(v, 1) for k, v in p.items() if v},
                "score": readiness_score(p), "limiter": limiter, "reason": reason,
                "readiness": ctx.signals.readiness,
                "limiter_reason": ctx.signals.limiter_reason}

    def calendar_window(day: Optional[str] = None, horizon_days: int = 7) -> dict:
        d = _date(day)
        w = window_for(db.typed_records("calendar", since=d,
                                        until=d + timedelta(days=horizon_days)),
                       d, horizon_days=horizon_days)
        return {
            "date": d.isoformat(), "committed_min": w.committed_min, "meeting_min": w.meeting_min,
            "max_session_min": w.max_session_min, "travel": w.travel,
            "late_finish": w.late_finish.isoformat(timespec="minutes") if w.late_finish else None,
            "free_slots": [(a.isoformat(timespec="minutes"), b.isoformat(timespec="minutes"))
                           for a, b in w.free_slots],
            "life_load_score": round(w.life_load_score, 1),
        }

    def energy_balance() -> dict:
        n = ctx.nutrition_state
        return {"kcal_intake": round(n.kcal_intake, 0), "protein_g": round(n.protein_g, 0),
                "protein_per_kg": round(n.protein_per_kg, 2), "carb_g": round(n.carb_g, 0),
                "fat_g": round(n.fat_g, 0), "balance_kcal": round(n.balance_kcal, 0),
                "carb_availability": n.carb_availability, "tdee_kcal": n.tdee_kcal,
                "alcohol_units": n.alcohol_units, "fasted_days_last_7": n.fasted_days_last_7}

    def search_guidelines(query: str, k: int = 5) -> list[dict]:
        if not query.strip():
            raise ToolError("guidelines.search: query must not be empty")
        hits = search(db, query, top_k=min(int(k), 10), vectors=vectors)
        out = []
        for h in hits:
            card = by_id.get(h.card_id)
            out.append({"id": h.card_id, "title": h.title, "modality": h.modality,
                        "body": card.body if card else h.body, "score": h.score,
                        "apply_when": card.when if card else [],
                        "do_not_apply_when": card.never if card else []})
        return out

    def recent_decisions(n: int = 10) -> list[dict]:
        return [{
            "date": s.date.isoformat(), "intent": s.intent, "session": s.session,
            "duration_min": s.duration_min, "rationale": s.rationale_excerpt,
        } for s in db.recent_summaries(ctx.date, n=n)]

    def _probe(duration_min: int, zone: str, day: Optional[str] = None) -> DayPlan:
        """A throwaway DayPlan carrying only the session being asked about.

        The macros are derived so the probe satisfies the same energy-consistency rule a
        committed plan must satisfy; the gate sees the same kind of object it will see later.
        """
        mass = ctx.profile.mass_kg
        protein_g, carb_g, fat_g = 1.6 * mass, 3.0 * mass, 0.9 * mass
        return DayPlan(
            date=_date(day),
            intent="quality" if zone in ("z4", "z5") else "aerobic",
            training={"type": "session", "duration_min": duration_min, "zone": zone},
            nutrition={"kcal": 4 * protein_g + 4 * carb_g + 9 * fat_g,
                       "protein_g": protein_g, "carb_g": carb_g, "fat_g": fat_g},
            recovery={"sleep_target_min": ctx.profile.sleep_need_min},
            rationale="projection probe built by the harness, never a committed plan",
            confidence=0.5,
        )

    def project_session(duration_min: int, zone: str, day: Optional[str] = None) -> dict:
        """What this session would do to the week — the number the safety gate will use."""
        if duration_min <= 0 or duration_min > 600:
            raise ToolError("load.project: duration_min must be 1..600")
        probe = _probe(duration_min, zone, day)
        load = projected_session_load(probe, ctx)
        week = week_to_date_load(ctx) + load
        prev = ctx.load.prev_weekly_load
        kcal = projected_session_kcal(probe, ctx)
        return {"session_load": round(load, 1), "projected_weekly_load": round(week, 1),
                "prev_weekly_load": round(prev, 1),
                "projected_delta_pct": round((week - prev) / prev * 100, 2) if prev else None,
                "session_kcal": round(kcal, 0),
                "week_to_date_before_session": round(week_to_date_load(ctx), 1)}

    def check_plan(plan: dict) -> dict:
        """Dry-run of the real gate. Agents may consult it; it still cannot authorise anything."""
        try:
            candidate = DayPlan.model_validate(plan)
        except Exception as exc:
            return {"ok": False, "error": f"plan is not a valid DayPlan: {exc}",
                    "violations": [], "blocks": 0, "warns": 0}
        vs = validate(ctx, candidate, catalog)
        return {"ok": not any(v.severity == "block" for v in vs),
                "violations": [v.model_dump() for v in vs],
                "blocks": sum(1 for v in vs if v.severity == "block"),
                "warns": sum(1 for v in vs if v.severity == "warn")}

    def session_kcal_for(duration_min: int, zone: str) -> dict:
        kcal = projected_session_kcal(_probe(duration_min, zone), ctx)
        return {"kcal": kcal, "hr_fraction": ZONE_HR.get(zone, 0.74),
                "daily_target_ceiling": round(ctx.profile.tdee_kcal + kcal, 0)}

    reg = {
        "state.detail": Tool("state.detail", "Full derived state for the decision day.",
                             state_detail, {"day": _day(ctx.date)}, (),
                             ("appraisal", "training", "nutrition", "recovery", "select")),
        "readiness.detail": Tool("readiness.detail", "Penalty budget and the dominant limiter.",
                                 readiness_detail, {}, (),
                                 ("appraisal", "recovery", "training", "select")),
        "calendar.window": Tool("calendar.window", "Free slots, committed minutes, travel, longest window.",
                                calendar_window,
                                {"day": _day(ctx.date),
                                 "horizon_days": {"type": "integer", "description": "1..14"}}, (),
                                ("appraisal", "training", "recovery", "select")),
        "nutrition.balance": Tool("nutrition.balance", "Recent intake, expenditure and energy balance.",
                                  energy_balance, {}, (), ("nutrition", "appraisal", "select")),
        "guidelines.search": Tool("guidelines.search",
                                  "Search the guideline cards. Returns ids to cite, never a decision.",
                                  search_guidelines,
                                  {"query": {"type": "string", "description": "plain-language question"},
                                   "k": {"type": "integer", "description": "results, max 10"}},
                                  ("query",),
                                  ("appraisal", "training", "nutrition", "recovery")),
        "history.recent": Tool("history.recent", "This athlete's own recent committed decisions.",
                               recent_decisions, {"n": {"type": "integer", "description": "1..30"}}, (),
                               ("appraisal", "training", "nutrition", "recovery")),
        "load.project": Tool("load.project",
                             "Project session load and the resulting week-over-week step.",
                             project_session,
                             {"duration_min": {"type": "integer", "description": "minutes"},
                              "zone": {"type": "string", "description": "z1..z5 or rpe"},
                              "day": _day(ctx.date)},
                             ("duration_min", "zone"), ("training", "select")),
        "plan.check": Tool("plan.check",
                           "Run the deterministic constraint gate against a draft plan.",
                           check_plan,
                           {"plan": {"type": "object", "description": "a draft DayPlan"}},
                           ("plan",), ("training", "nutrition", "recovery", "select")),
        "energy.for_session": Tool("energy.for_session", "Estimated kcal for a proposed session.",
                                   session_kcal_for,
                                   {"duration_min": {"type": "integer", "description": "minutes"},
                                    "zone": {"type": "string", "description": "z1..z5 or rpe"}},
                                   ("duration_min", "zone"), ("nutrition", "training")),
    }
    return reg


class Toolbox:
    """Registry + namespace enforcement + tracing for one agent."""

    def __init__(self, registry: dict[str, Tool], agent: str, tracer: Optional[Tracer] = None,
                 trace_id: Optional[str] = None):
        self.registry = registry
        self.agent = agent
        self.tracer = tracer
        self.trace_id = trace_id
        self.allowed = [name for name, t in registry.items() if agent in t.agents]
        self.calls: list[dict] = []

    def spec(self) -> list[dict]:
        return [self.registry[n].spec() for n in self.allowed]

    def prompt_block(self) -> str:
        return "\n".join(f"- {n}: {self.registry[n].description}" for n in self.allowed)

    def call(self, name: str, args: Optional[dict] = None) -> Any:
        args = args or {}
        started = time.perf_counter()
        error = None
        refused = False
        value = None
        if name not in self.registry:
            error = f"unknown tool {name!r}"
        elif name not in self.allowed:
            error = f"tool {name!r} is not in the {self.agent} namespace"
            refused = True
        else:
            try:
                self.registry[name].check(args)
                value = self.registry[name].fn(**args)
            except ToolError as exc:
                error = str(exc)
        record = {
            "tool": name, "args": args, "ok": error is None, "error": error,
            "refused": refused,
            "ms": round((time.perf_counter() - started) * 1000, 1),
        }
        self.calls.append(record)
        if self.tracer is not None:
            self.tracer.record("tool_call", tool=name, agent=self.agent,
                               args_json=json.dumps(args, sort_keys=True),
                               error=error, refused=refused, latency_ms=record["ms"],
                               trace_id=self.trace_id)
        if error:
            raise DisallowedTool(error) if refused else ToolError(error)
        return value

    def refused(self, name: str) -> bool:
        """Asking is allowed to fail loudly: the model must not get a silent yes."""
        return name not in self.allowed
