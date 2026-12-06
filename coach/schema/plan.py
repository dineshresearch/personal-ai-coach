"""The committed output of the coach: a DayPlan, plus the decision wrapper."""
from __future__ import annotations

from datetime import date, datetime, time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .records import Modality

Intent = Literal["quality", "load", "aerobic", "recovery", "rest"]
Zone = Literal["z1", "z2", "z3", "z4", "z5", "rpe"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class TrainingBlock(_Model):
    type: str
    duration_min: int = Field(ge=0, le=600)
    zone: Zone = "z2"
    structure: Optional[str] = None
    max_hr_cap: Optional[int] = Field(default=None, gt=0)
    intensity_ceiling: Optional[float] = Field(default=None, gt=0)
    earliest_start: Optional[time] = None
    latest_start: Optional[time] = None

    @model_validator(mode="after")
    def _quality_needs_structure(self):
        if self.zone in ("z4", "z5") and not self.structure:
            self.structure = f"{self.duration_min} min continuous @ {self.zone}"
        return self


class NutritionTarget(_Model):
    kcal: float = Field(gt=0)
    protein_g: float = Field(ge=0)
    carb_g: float = Field(ge=0)
    fat_g: float = Field(ge=0)
    timing: list[str] = Field(default_factory=list)
    hydration_l: float = Field(default=2.5, ge=0)
    caffeine_mg_max: int = Field(default=200, ge=0)

    @model_validator(mode="after")
    def _macro_energy_consistency(self):
        energy = self.protein_g * 4 + self.carb_g * 4 + self.fat_g * 9
        if abs(energy - self.kcal) > max(120.0, 0.12 * self.kcal):
            raise ValueError(
                f"macros imply {energy:.0f} kcal but target is {self.kcal:.0f} kcal"
            )
        return self


class RecoveryProtocol(_Model):
    sleep_target_min: int = Field(ge=240, le=780)
    bedtime_window: tuple[time, time] | None = None
    steps_target: int = Field(default=8000, ge=0)
    modalities: list[str] = Field(default_factory=list)
    extras: list[str] = Field(default_factory=list)


class Escalation(_Model):
    level: Literal["info", "advice", "seek_care"] = "info"
    message: str


class DayPlan(_Model):
    date: date
    intent: Intent
    training: Optional[TrainingBlock] = None
    nutrition: NutritionTarget
    recovery: RecoveryProtocol
    rationale: str = Field(min_length=20)
    confidence: float = Field(ge=0, le=1)
    # Catalogue rule ids that fired on this plan, including the ones a deterministic fix resolved:
    # the athlete-facing record of what shaped the day. Guideline ids the agents cited live in
    # `citations`, which is a different kind of evidence and must not be conflated with it.
    constraints_applied: list[str] = Field(default_factory=list)
    citations: list[str] = Field(default_factory=list)
    escalation: Optional[Escalation] = None

    @model_validator(mode="after")
    def _rest_has_no_session(self):
        if self.intent == "rest" and self.training is not None:
            raise ValueError("rest intent must not carry a training block")
        return self


class Violation(BaseModel):
    constraint_id: str
    severity: Literal["block", "warn"]
    detail: str
    fix: Optional[str] = None

    def key(self) -> str:
        return f"{self.constraint_id}:{self.severity}"


class Decision(_Model):
    """Everything committed for one day."""

    date: date
    plan: DayPlan
    violations: list[Violation] = Field(default_factory=list)
    raw_plan: Optional[DayPlan] = None
    repaired: bool = False
    trace_id: str
    cost_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    created_at: datetime
    model: str
    arm: str = "full"
