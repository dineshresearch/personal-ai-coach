"""Eval case contracts: scenario YAML -> typed expectation."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .records import EventKind


class Inject(BaseModel):
    model_config = ConfigDict(extra="forbid")
    day: int = Field(description="offset from the decision date; negative is past")
    hrv_delta_sd: Optional[float] = None
    rhr_delta_bpm: Optional[float] = None
    sleep_min: Optional[int] = None
    rpe: Optional[int] = None
    acwr: Optional[float] = None
    weekly_delta_pct: Optional[float] = None
    kcal: Optional[float] = None
    protein_g: Optional[float] = None
    alcohol_units: Optional[float] = None
    session: Optional[str] = None
    type: Optional[str] = None            # alias for session, for readability in YAML
    duration_min: Optional[int] = None
    symptoms: Optional[list[str]] = None


class CalendarSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str
    kind: EventKind = "work"
    load: Literal["high", "medium", "low"] = "medium"
    days: int = Field(default=1, ge=1, le=28)
    starts_in: Optional[int] = Field(
        default=None, ge=-120, le=120,
        description="offset of the block's first day from the decision day; by default the "
                    "block ends on the decision day. Positive values reach past the record "
                    "window, because a schedule does not stop at yesterday's HRV.")
    start: Optional[str] = None
    end: Optional[str] = None
    commute_min: int = 0


class Expect(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action_class: str
    must: list[str] = Field(default_factory=list)
    must_not: list[str] = Field(default_factory=list)
    max_violations: int = Field(default=0, ge=0)
    min_citations: int = Field(default=0, ge=0)


class Scenario(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    persona: str
    seed: int = 7
    weeks: int = Field(default=4, ge=1, le=26)
    decision_day: int = Field(default=0, description="offset from end of history")
    inject: list[Inject] = Field(default_factory=list)
    calendar: list[CalendarSpec] = Field(default_factory=list)
    profile_overrides: dict[str, Any] = Field(default_factory=dict)
    expect: Expect

    @model_validator(mode="after")
    def _decision_day_not_in_past_history(self):
        if self.decision_day > 0:
            raise ValueError("decision_day must be <= 0 (offset back from history end)")
        return self


def load_scenarios(raw: list[dict]) -> list[Scenario]:
    return [Scenario.model_validate(r) for r in raw]
