from __future__ import annotations

from datetime import date, datetime
from enum import StrEnum
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Mode(StrEnum):
    auto = "auto"
    instant = "instant"
    thinking = "thinking"
    deep_thinking = "deep_thinking"
    web_search = "web_search"
    search_thinking = "search_thinking"
    deep_research = "deep_research"


class RunRequest(Contract):
    message: str = Field(min_length=1, max_length=4000)
    date: date
    mode: Mode = Mode.auto
    search: bool = False
    effort: Literal["auto", "low", "medium", "high"] = "auto"
    provider: Literal["sim", "hosted"] = "sim"
    conversation_id: str | None = Field(default=None, max_length=80, pattern=r"^[a-zA-Z0-9_-]+$")
    task: Literal["auto", "question", "plan", "adjust", "sources", "research"] = "auto"
    max_usd: float = Field(default=0.05, gt=0, le=1)
    duration_cap_min: int | None = Field(default=None, ge=10, le=240)
    rest: bool = False


class PublicTraceEvent(Contract):
    schema_version: int = 1
    run_id: str
    conversation_id: str
    seq: int
    event: str
    timestamp: datetime
    span_id: str
    parent_span_id: str | None = None
    stage: str = "run"
    status: str = "running"
    payload: dict[str, Any] = Field(default_factory=dict)


class EvidenceRef(Contract):
    id: str
    title: str
    kind: Literal["guideline", "precedent", "web"] = "guideline"
    url: str | None = None
    publisher: str = "Coach prototype"
    excerpt: str = ""
    review_status: str = "unreviewed internal heuristic"
    retrieved_at: str | None = None
    evidence_strength: str = "internal_heuristic"


class DataQuality(Contract):
    status: Literal["ready", "limited", "empty"]
    simulated: bool
    latest_date: str | None = None
    missing: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    counts: dict[str, int] = Field(default_factory=dict)
    sleep_days: int = 0
    history_days: int = 0
    sources: list[str] = Field(default_factory=list)


class PlanOutcome(StrEnum):
    draft = "draft"
    accepted = "accepted"
    rejected = "rejected"
    superseded = "superseded"
    insufficient_data = "insufficient_data"
    escalated = "escalated"


class PlanRevision(Contract):
    id: str
    run_id: str
    date: date
    version: int
    outcome: PlanOutcome
    context_hash: str
    plan: dict[str, Any]
    evidence: list[EvidenceRef]
    verdicts: list[dict[str, Any]]
    trace_id: str
    created_at: datetime


class RunState(Contract):
    id: str
    conversation_id: str
    status: Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]
    request: RunRequest
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: datetime
    updated_at: datetime


class ProviderCapabilities(Contract):
    id: str
    name: str
    available: bool
    reason: str = ""
    streaming: bool = False
    structured: bool = True
    efforts: list[str] = Field(default_factory=lambda: ["auto"])
    cost_kind: str = "simulated"


class FeedbackRecord(Contract):
    date: date
    adherence: Literal["followed", "partial", "skipped"]
    perceived_effort: int | None = Field(default=None, ge=1, le=10)
    actual_duration_min: int | None = Field(default=None, ge=0, le=1440)
    note: str = Field(default="", max_length=1000)
    revision_id: str | None = Field(default=None, max_length=80)


class Settings(Contract):
    hosted_consent: bool = False
    search_consent: bool = False
    adult_confirmed: bool = False
    applicability_confirmed: bool = False
    daily_budget_usd: float = Field(default=0.5, gt=0, le=15)
    run_budget_usd: float = Field(default=0.05, gt=0, le=1)
    retention_days: int = Field(default=30, ge=1, le=365)
    timezone: str = "Europe/London"
    appearance: Literal["light", "dark", "system"] = "light"

    @field_validator("timezone")
    @classmethod
    def known_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("unknown IANA timezone") from exc
        return value


class ImportRequest(Contract):
    format: Literal["jsonl", "ics", "food", "apple", "profile", "backup"]
    content: str = Field(min_length=1, max_length=32_000_000)
    filename: str = Field(default="export", max_length=180)
    timezone: str = "Europe/London"

    @model_validator(mode="after")
    def bounded_content(self):
        limit = 32_000_000 if self.format == "backup" else 2_000_000
        if len(self.content.encode("utf-8")) > limit:
            raise ValueError("Import exceeds its format size limit")
        return self


class ImportCommit(Contract):
    preview_id: str


class Confirmation(Contract):
    confirmation: str


class ProfileInput(Contract):
    profile: dict[str, Any]
