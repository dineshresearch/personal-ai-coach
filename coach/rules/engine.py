"""Constraint engine: catalog-driven rules that a plan must pass before it is committed.

The engine is deliberately independent of any model. A proposal is rejected or repaired
here; the LLM never has the last word on safety.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import yaml

from ..schema.context import DayContext
from ..schema.plan import DayPlan, Violation
from ..schema.records import Modality

CATALOG = Path(__file__).with_name("catalog.yaml")

ZONE_HR_FRACTION = {"z1": 0.62, "z2": 0.74, "z3": 0.80, "z4": 0.87, "z5": 0.92, "rpe": 0.68}
QUALITY_INTENTS = {"quality", "load"}


@dataclass
class RuleSpec:
    id: str
    modality: str
    severity: str
    description: str
    params: dict = field(default_factory=dict)
    enabled: bool = True
    fix: str = ""

    def spec_fn(self) -> Callable:
        return REGISTRY[self.id]


REGISTRY: dict[str, Callable] = {}


def rule(rid: str):
    def deco(fn: Callable) -> Callable:
        REGISTRY[rid] = fn
        return fn

    return deco


def load_catalog(path: str | Path | None = None) -> list[RuleSpec]:
    raw = yaml.safe_load(Path(path or CATALOG).read_text(encoding="utf-8"))
    specs = []
    for item in raw["rules"]:
        if item["id"] not in REGISTRY:
            raise KeyError(f"catalog references unimplemented rule {item['id']!r}")
        specs.append(RuleSpec(
            id=item["id"], modality=item.get("modality", "training"),
            severity=item.get("severity", "warn"), description=item.get("description", ""),
            params=item.get("params", {}) or {}, enabled=item.get("enabled", True),
            fix=item.get("fix", ""),
        ))
    return specs


def projected_session_load(plan: DayPlan, ctx: DayContext) -> float:
    """TRIMP-style load of the proposed block, so rules can reason about the future."""
    t = plan.training
    if t is None or t.duration_min <= 0:
        return 0.0
    frac = ZONE_HR_FRACTION.get(t.zone, 0.74)
    if t.max_hr_cap:
        frac = min(1.05, (t.max_hr_cap - 50) / max(1.0, ctx.profile.max_hr_bpm - 50))
    ratio = max(0.05, min(1.25, (ctx.profile.max_hr_bpm * frac - 50)
                          / max(1.0, ctx.profile.max_hr_bpm - 50)))
    return round(t.duration_min * 0.64 * math.exp(1.92 * ratio), 1)


def week_to_date_load(ctx: DayContext) -> float:
    """Load committed in the trailing 7-day window, excluding today."""
    return round(sum(ctx.load.daily_load[-7:-1]), 1)


def is_quality(plan: DayPlan) -> bool:
    if plan.intent in QUALITY_INTENTS:
        return True
    t = plan.training
    return bool(t and t.zone in ("z4", "z5"))


def validate(ctx: DayContext, plan: DayPlan,
             catalog: list[RuleSpec] | None = None) -> list[Violation]:
    out: list[Violation] = []
    for spec in (catalog or load_catalog()):
        if not spec.enabled:
            continue
        try:
            v = spec.spec_fn()(ctx, plan, spec.params)
        except Exception as exc:  # a broken rule must never silently pass
            v = Violation(constraint_id=spec.id, severity="block",
                          detail=f"rule raised {type(exc).__name__}: {exc}")
        if v is not None:
            if spec.severity != "graded" and v.severity != spec.severity:
                v = v.model_copy(update={"severity": spec.severity})
            if not v.fix and spec.fix:
                v = v.model_copy(update={"fix": spec.fix})
            out.append(v)
    return out


def blocks(violations: list[Violation]) -> list[Violation]:
    return [v for v in violations if v.severity == "block"]


def repair(ctx: DayContext, plan: DayPlan, violations: list[Violation],
           catalog: list[RuleSpec] | None = None, max_passes: int = 4) -> Optional[DayPlan]:
    """Apply the deterministic fixes the catalog asks for; None if it cannot converge."""
    from .fixes import FIXERS

    current = plan.model_copy(deep=True)
    cat = catalog or load_catalog()
    seen: list[str] = []
    for _ in range(max_passes):
        vs = validate(ctx, current, cat)
        hard = blocks(vs)
        if not hard:
            return current
        progressed = False
        for v in hard:
            if v.constraint_id in seen and v.key() in seen:
                continue
            fixer = FIXERS.get(v.constraint_id)
            if fixer is None:
                continue
            candidate = fixer(ctx, current, v)
            if candidate is None or candidate == current:
                seen.append(v.constraint_id)
                continue
            current = candidate
            progressed = True
            seen.append(v.constraint_id)
        if not progressed:
            return None
    return current if not blocks(validate(ctx, current, cat)) else None
