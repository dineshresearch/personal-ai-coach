"""DayContext: the blackboard every agent reads, and its derived sub-states."""
from __future__ import annotations

from datetime import date, datetime, time
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .plan import Decision, Intent
from .records import CalendarEvent, Profile


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Signals(_Model):
    """Readiness-side physiology, all derived, never raw."""

    date: date
    hrv_ms: Optional[float] = None
    hrv_baseline_ms: Optional[float] = None
    hrv_delta_sd: float = 0.0
    resting_hr: Optional[float] = None
    resting_hr_baseline: Optional[float] = None
    rhr_delta_bpm: float = 0.0
    sleep_min_last: int = 0
    sleep_need_min: int = 480
    sleep_debt_min: float = 0.0
    sleep_efficiency: float = 0.0
    sleep_consistency: float = 0.0
    rem_pct: float = 0.0
    readiness: float = Field(ge=0, le=100)
    limiter: Literal["sleep", "autonomic", "load", "life_stress", "nutrition", "none"] = "none"
    limiter_reason: str = ""
    symptoms: list[str] = Field(default_factory=list)


class LoadState(_Model):
    acute_load: float = 0.0
    chronic_load: float = 0.0
    acwr: float = 0.0
    monotony: float = 0.0
    strain: float = 0.0
    weekly_load: float = 0.0
    prev_weekly_load: float = 0.0
    weekly_delta_pct: float = 0.0
    sessions_this_week: int = 0
    rest_days_this_week: int = 0
    quality_days_last_7: int = 0
    last_quality_days_ago: Optional[int] = None
    daily_load: list[float] = Field(default_factory=list)
    fitness_trend_28d: float = 0.0


class CalendarWindow(_Model):
    date: date
    events: list[CalendarEvent] = Field(default_factory=list)
    horizon_days: int = 7
    committed_min: int = 0
    meeting_min: int = 0
    deep_work_min: int = 0
    commute_min: int = 0
    travel: bool = False
    late_finish: Optional[time] = None
    free_slots: list[tuple[time, time]] = Field(default_factory=list)
    max_session_min: int = 60
    conflict_titles: list[str] = Field(default_factory=list)
    life_load_score: float = 0.0
    next_days: list["CalendarWindow"] = Field(default_factory=list)


class NutritionState(_Model):
    date: date
    kcal_intake: float = 0.0
    protein_g: float = 0.0
    carb_g: float = 0.0
    fat_g: float = 0.0
    alcohol_units: float = 0.0
    tdee_kcal: float = 2500.0
    energy_expenditure_kcal: float = 0.0
    balance_kcal: float = 0.0
    protein_per_kg: float = 0.0
    carb_availability: Literal["low", "adequate", "high"] = "adequate"
    fasted_days_last_7: int = 0
    weight_kg: Optional[float] = None
    weight_trend_14d: float = 0.0


class DecisionSummary(_Model):
    date: date
    intent: Intent
    session: str
    duration_min: int
    load: Optional[float] = None
    adherence: Optional[float] = None
    response: Optional[str] = None
    rationale_excerpt: str = ""

    @classmethod
    def from_decision(cls, d: Decision, load: float, adherence: float | None = None,
                      response: str | None = None) -> "DecisionSummary":
        t = d.plan.training
        return cls(
            date=d.date,
            intent=d.plan.intent,
            session=(t.type if t else "rest"),
            duration_min=(t.duration_min if t else 0),
            load=round(load, 1),
            adherence=adherence,
            response=response,
            rationale_excerpt=d.plan.rationale[:160],
        )


class DayContext(_Model):
    date: date
    profile: Profile
    signals: Signals
    load: LoadState
    calendar: CalendarWindow
    nutrition_state: NutritionState
    recent: list[DecisionSummary] = Field(default_factory=list)
    limits: list[str] = Field(default_factory=list)
    week_target_sessions: int = 5
    days_to_race: Optional[int] = None
    days_since_race: Optional[int] = None
    generated_at: Optional[datetime] = None

    def describe(self) -> str:
        s, l, c, n = self.signals, self.load, self.calendar, self.nutrition_state
        return (
            f"{self.date.isoformat()} | readiness {s.readiness:.0f} limiter={s.limiter} | "
            f"hrv {s.hrv_delta_sd:+.2f}sd rhr {s.rhr_delta_bpm:+.0f}bpm debt {s.sleep_debt_min:.0f}m | "
            f"acwr {l.acwr:.2f} week {l.weekly_load:.0f} delta {l.weekly_delta_pct:+.1f}% "
            f"q7 {l.quality_days_last_7} rest {l.rest_days_this_week} | "
            f"cal committed {c.committed_min}m travel={c.travel} free={len(c.free_slots)} | "
            f"energy bal {n.balance_kcal:+.0f}kcal protein {n.protein_g:.0f}g "
            f"({n.protein_per_kg:.1f}g/kg) carb {n.carb_availability}"
        )


class Appraisal(BaseModel):
    limiter: str
    severity: Literal["none", "mild", "moderate", "high"] = "none"
    headline: str = ""
    recommended_intent: Intent = "aerobic"
    reasons: list[str] = Field(default_factory=list)


class Hit(BaseModel):
    card_id: str
    score: float
    title: str
    body: str
    modality: str
    lexical_rank: Optional[int] = None
    dense_rank: Optional[int] = None


class RetrievalPack(BaseModel):
    query: str
    cards: list[Hit] = Field(default_factory=list)
    precedents: list[DecisionSummary] = Field(default_factory=list)

    def card_ids(self) -> list[str]:
        return [c.card_id for c in self.cards]


CalendarWindow.model_rebuild()
