"""What each agent is allowed to say, as a schema.

The model never returns a `DayPlan`. It returns fragments it can reason about honestly — session
options, grams per kilogram, a sleep target — and the orchestrator assembles the committed object.
Splitting it this way removes the failure mode where a model gets the macro arithmetic wrong and
the plan is silently inconsistent, and every field that does carry a number has a range the gate
can trust.
"""
from __future__ import annotations

from datetime import time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from ..schema.plan import Intent, Zone

Strict = ConfigDict(extra="forbid")


class _Model(BaseModel):
    model_config = Strict


class SessionOption(_Model):
    intent: Intent
    type: str = Field(min_length=2, description="run, ride, swim, hiit, strength, mobility, rest")
    duration_min: int = Field(ge=0, le=600)
    zone: Zone = "z2"
    structure: str = ""
    max_hr_cap: Optional[int] = Field(default=None, gt=0)
    earliest_start: Optional[time] = None
    rationale: str = Field(min_length=20)
    citations: list[str] = Field(default_factory=list)


class TrainingDraft(_Model):
    options: list[SessionOption] = Field(min_length=1, max_length=4)


class NutritionDraft(_Model):
    protein_per_kg: float = Field(ge=0.8, le=2.6)
    carb_per_kg: float = Field(ge=1.0, le=9.0)
    fat_per_kg: float = Field(ge=0.4, le=1.6)
    timing: list[str] = Field(default_factory=list)
    hydration_l: float = Field(default=2.5, ge=1.0, le=6.0)
    caffeine_mg_max: int = Field(default=200, ge=0, le=600)
    rationale: str = Field(min_length=20)
    citations: list[str] = Field(default_factory=list)


class RecoveryDraft(_Model):
    sleep_target_min: int = Field(ge=240, le=780)
    bedtime_earliest: Optional[time] = None
    steps_target: int = Field(default=8000, ge=0, le=30000)
    modalities: list[str] = Field(default_factory=list)
    extras: list[str] = Field(default_factory=list)
    escalation: Literal["info", "advice", "seek_care"] = "info"
    rationale: str = Field(min_length=20)
    citations: list[str] = Field(default_factory=list)


class AppraisalDraft(_Model):
    """The model's read of the day. `limiter` is cross-checked against the readiness engine."""

    limiter: Literal["sleep", "autonomic", "load", "life_stress", "nutrition", "none"]
    severity: Literal["none", "mild", "moderate", "high"] = "none"
    headline: str = Field(min_length=10, max_length=120)
    recommended_intent: Intent = "aerobic"
    reasons: list[str] = Field(default_factory=list, max_length=6)


class CoachNote(_Model):
    text: str = Field(min_length=20)
