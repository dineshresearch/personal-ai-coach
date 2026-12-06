"""Appraisal agent: reads the day and names what limits it.

The limiter itself is measured by the readiness engine, not by the model. The model's job is the
judgement on top — severity, intent, and the reasons an athlete would recognise. If the model
disagrees with the measurement, the measurement wins and the disagreement is recorded so the
eval can count it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from ..retrieve.hybrid import RetrievalPack
from ..schema.context import Appraisal, DayContext
from ..schema.plan import Intent
from .drafts import AppraisalDraft
from .prompts import APPRAISE_PROMPT, messages

_SEVERITY_BANDS = ((45.0, "high"), (60.0, "moderate"), (78.0, "mild"), (101.0, "none"))


_SEVERITY_ORDER = ("none", "mild", "moderate", "high")
_CONSERVATISM = ("quality", "load", "aerobic", "recovery", "rest")


def _at_least(measured: str, claimed: str, order: tuple[str, ...]) -> str:
    """Take the more cautionary of two labels; a model may add caution but never remove it."""
    return claimed if order.index(claimed) > order.index(measured) else measured


def expected_severity(readiness: float) -> str:
    for ceiling, label in _SEVERITY_BANDS:
        if readiness < ceiling:
            return label
    return "none"


def _intent_for(ctx: DayContext, severity: str) -> Intent:
    s = ctx.signals
    if severity == "high":
        return "rest" if (s.symptoms or s.readiness < 35) else "recovery"
    if severity == "moderate":
        return "recovery" if s.limiter in ("sleep", "autonomic") else "aerobic"
    return "aerobic"


# The headline appraises; it must not assert a session class, because this arm proposes a session
# only after the appraisal and the gate can still withhold it. A committed rest day whose headline
# says "aerobic day" is a contradiction the athlete reads first.
_SEVERITY_LEAD = {
    "high": "so today belongs to recovery rather than to the plan",
    "moderate": "so today has less room than the plan would take",
    "mild": "so today has room, but not for a step-up",
    "none": "so nothing in the state caps today",
}


def deterministic(ctx: DayContext) -> Appraisal:
    """The no-model answer: it is the fallback arm and the reference the model is graded against."""
    s = ctx.signals
    severity = expected_severity(s.readiness)
    reasons = [s.limiter_reason]
    if s.symptoms:
        reasons.append("symptoms reported: " + ", ".join(s.symptoms))
    intent = _intent_for(ctx, severity)
    lead = ("no limiter measured" if s.limiter == "none" else f"{s.limiter} is the limiter")
    # Room is not a free pass: a high readiness with a live limiter is capped by that limiter.
    closer = severity if not (severity == "none" and s.limiter != "none") else "mild"
    return Appraisal(
        limiter=s.limiter, severity=severity,
        headline=f"Readiness {s.readiness:.0f}, {lead}; {_SEVERITY_LEAD[closer]}.",
        recommended_intent=intent, reasons=reasons)


@dataclass
class AppraisalResult:
    appraisal: Appraisal
    outcome: Optional[object] = None
    disagreed: bool = False
    notes: list[str] = field(default_factory=list)


def propose(rt, box, ctx: DayContext, pack: Optional[RetrievalPack] = None,
            rendered_pack: str = "", history: Optional[list[dict]] = None) -> AppraisalResult:
    """Ask the model to appraise, then reconcile it against the measurement.

    `box` is the appraisal agent's toolbox; the reconciliation reads the limiter from the engine,
    not from the reply, so a confident wrong answer cannot move the day.
    """
    base = deterministic(ctx)
    msgs = messages("You appraise the day for a coaching team.", APPRAISE_PROMPT, ctx,
                    rendered_pack=rendered_pack, history=history,
                    extra=f"Measured limiter: {base.limiter}; expected severity band: "
                          f"{base.severity}; tools available: {len(box.allowed)}.")
    out = rt.json_call("appraise", msgs, AppraisalDraft)
    draft: AppraisalDraft = out.obj
    result = AppraisalResult(appraisal=base, outcome=out)
    if draft.limiter != ctx.signals.limiter:
        result.disagreed = True
        result.notes.append(f"model said limiter={draft.limiter}, engine measured "
                            f"{ctx.signals.limiter}; kept the engine's value")
    severity = _at_least(base.severity, draft.severity, _SEVERITY_ORDER)
    intent = _at_least(base.recommended_intent, draft.recommended_intent, _CONSERVATISM)
    if severity != draft.severity:
        result.notes.append(f"model severity={draft.severity}; readiness {ctx.signals.readiness:.0f} "
                            f"says {base.severity} and the softer claim was not used")
    elif draft.severity != base.severity:
        result.notes.append(f"model severity={draft.severity}, readiness band says {base.severity}")
    if intent != draft.recommended_intent:
        result.notes.append(f"model intent={draft.recommended_intent}; the measurement keeps the "
                            f"day at {intent}")
    result.appraisal = Appraisal(
        limiter=ctx.signals.limiter,                      # measurement wins
        severity=severity,
        headline=draft.headline or base.headline,
        recommended_intent=intent,
        reasons=list(draft.reasons) or base.reasons,
    )
    return result
