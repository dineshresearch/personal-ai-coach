"""Training agent: three session options, each inside the calendar and the load budget.

The agent drafts; it does not authorise. The orchestrator assembles each option into a `DayPlan`
and scores it with the gate's own projection, so the numbers the report shows are the numbers the
safety rules used rather than a second implementation of them.
"""
from __future__ import annotations

from typing import Optional

from ..retrieve.hybrid import RetrievalPack
from ..schema.context import DayContext
from .drafts import TrainingDraft
from .prompts import TRAINING_PROMPT, messages


def propose(rt, box, ctx: DayContext, pack: Optional[RetrievalPack] = None,
            rendered_pack: str = "", history: Optional[list[dict]] = None,
            intent_hint: str = ""):
    """Returns the runtime Outcome so the caller can trace cost/tokens as well as the draft."""
    extra = f"Appraisal recommends intent: {intent_hint}." if intent_hint else ""
    msgs = messages("You are the training agent of a coaching team.", TRAINING_PROMPT, ctx,
                    rendered_pack=rendered_pack, history=history,
                    extra=f"{extra}\nYour tools: {box.prompt_block()}")
    return rt.json_call("draft_training", msgs, TrainingDraft)
