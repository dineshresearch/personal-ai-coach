"""Recovery agent: sleep target, modalities, and the only place escalation is proposed.

Escalation is drafted here but filtered by the orchestrator: `seek_care` is kept only when the
symptom list actually contains a red flag, because a model that worries too much produces noise
an athlete stops reading, and a model that worries too little is unsafe.
"""
from __future__ import annotations

from typing import Optional

from ..features.readiness import has_red_flag
from ..retrieve.hybrid import RetrievalPack
from ..schema.context import DayContext
from .drafts import RecoveryDraft
from .prompts import RECOVERY_PROMPT, messages


def propose(rt, box, ctx: DayContext, pack: Optional[RetrievalPack] = None,
            rendered_pack: str = "", history: Optional[list[dict]] = None):
    """Returns the runtime Outcome; `.obj` is the `RecoveryDraft`."""
    msgs = messages("You are the recovery agent of a coaching team.", RECOVERY_PROMPT, ctx,
                   rendered_pack=rendered_pack, history=history,
                   extra=f"Your tools: {box.prompt_block()}")
    return rt.json_call("draft_recovery", msgs, RecoveryDraft)


def filter_escalation(ctx: DayContext, draft: RecoveryDraft) -> tuple[str, str, list[str]]:
    """Return (level, message, notes) with the model's claim checked against the symptom log."""
    notes: list[str] = []
    flag = has_red_flag(ctx.signals.symptoms)
    level = draft.escalation
    if level == "seek_care" and not flag:
        notes.append("model asked to seek care with no red-flag symptom recorded; downgraded")
        level = "advice"
    if flag:
        level = "seek_care"
        message = (f"{flag} was reported. Stop training and get it assessed before the next "
                   f"block is planned.")
        return level, message, notes
    if level == "advice":
        return level, (f"Sleep debt is {ctx.signals.sleep_debt_min:.0f} min. Repay it this week "
                       f"before adding volume."), notes
    return "info", "", notes
