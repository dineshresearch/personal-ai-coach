"""Typed physiological / schedule records — the canonical ingestion vocabulary."""
from __future__ import annotations

from datetime import date, datetime
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["training", "nutrition", "recovery"]
WorkoutType = Literal["run", "ride", "swim", "strength", "zone2", "hiit", "match", "rest"]
EventKind = Literal["work", "travel", "family", "gym", "social", "race", "other"]
EventLoad = Literal["high", "medium", "low"]
MealSlot = Literal["breakfast", "lunch", "dinner", "snack"]

RECORD_KINDS = ("sleep", "workout", "calendar", "meal", "body", "note")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True, allow_inf_nan=False)


class SleepSession(_Model):
    source: str
    date: date
    bedtime: datetime
    waketime: datetime
    total_min: int = Field(ge=0)
    efficiency: float = Field(ge=0, le=1, description="sleeping minutes / time in bed")
    stages: dict[str, int] = Field(default_factory=dict)
    hrv_overnight_ms: Optional[float] = Field(default=None, ge=0)
    resting_hr_bpm: Optional[float] = Field(default=None, gt=0)


class Workout(_Model):
    source: str
    start: datetime
    duration_min: int = Field(ge=0)
    type: WorkoutType
    avg_hr: Optional[float] = Field(default=None, gt=0)
    max_hr: Optional[float] = Field(default=None, gt=0)
    hr_zones_min: Optional[dict[str, int]] = None
    trimp: Optional[float] = Field(default=None, ge=0)
    rpe: Optional[int] = Field(default=None, ge=1, le=10)
    distance_km: Optional[float] = Field(default=None, ge=0)


class CalendarEvent(_Model):
    start: datetime
    end: datetime
    title: str
    kind: EventKind = "other"
    load: EventLoad = "low"
    commute_min: int = Field(default=0, ge=0)


class MealLog(_Model):
    date: date
    slot: MealSlot
    items: list[str] = Field(default_factory=list)
    kcal: Optional[float] = Field(default=None, ge=0)
    protein_g: Optional[float] = Field(default=None, ge=0)
    carb_g: Optional[float] = Field(default=None, ge=0)
    fat_g: Optional[float] = Field(default=None, ge=0)
    alcohol_units: Optional[float] = Field(default=None, ge=0)


class BodyMetrics(_Model):
    date: date
    weight_kg: Optional[float] = Field(default=None, gt=0)
    body_fat_pct: Optional[float] = Field(default=None, ge=0, le=100)
    notes: Optional[str] = None


class Note(_Model):
    date: date
    text: str
    symptoms: list[str] = Field(default_factory=list)


class Profile(_Model):
    athlete_id: str
    display_name: str = "Athlete"
    birth_year: int = 1988
    sex: Literal["male", "female", "other"] = "male"
    mass_kg: float = Field(gt=0)
    height_cm: float = Field(gt=0)
    max_hr_bpm: float = Field(gt=0)
    lthr_bpm: float = Field(gt=0)
    tdee_kcal: float = Field(gt=0)
    sleep_need_min: int = Field(ge=240, le=720)
    goal: Literal["endurance", "fat_loss", "performance", "general_health"] = "endurance"
    weekly_sessions_target: int = Field(default=5, ge=0, le=14)
    injuries: list[str] = Field(default_factory=list)
    medications: list[str] = Field(default_factory=list)
    dietary: list[str] = Field(default_factory=list)
    timezone: str = "Europe/London"


Record = SleepSession | Workout | CalendarEvent | MealLog | BodyMetrics | Note
