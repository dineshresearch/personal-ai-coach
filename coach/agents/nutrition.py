"""Nutrition agent: intake expressed per kilogram, never as a total.

Asking for g/kg means the model never has to do arithmetic it is bad at. The orchestrator
multiplies by body mass, derives the energy total from the macros, and the plan schema then
refuses to commit a target whose macros do not add up to its kcal.
"""
from __future__ import annotations

from typing import Optional

from ..retrieve.hybrid import RetrievalPack
from ..schema.context import DayContext
from .drafts import NutritionDraft
from .prompts import NUTRITION_PROMPT, messages, session_block


def propose(rt, box, ctx: DayContext, pack: Optional[RetrievalPack] = None,
            rendered_pack: str = "", history: Optional[list[dict]] = None,
            lead_session: Optional[dict] = None):
    """Returns the runtime Outcome; `.obj` is the `NutritionDraft`."""
    msgs = messages("You are the nutrition agent of a coaching team.", NUTRITION_PROMPT, ctx,
                    rendered_pack=rendered_pack, history=history,
                    extra=session_block(lead_session or {})
                          + f"\nYour tools: {box.prompt_block()}")
    return rt.json_call("draft_nutrition", msgs, NutritionDraft)


def to_target(ctx: DayContext, draft: NutritionDraft) -> dict:
    """Convert grams/kg into absolute grams, deriving kcal so the schema's consistency rule holds."""
    mass = ctx.profile.mass_kg
    protein_g = round(draft.protein_per_kg * mass, 1)
    carb_g = round(draft.carb_per_kg * mass, 1)
    fat_g = round(draft.fat_per_kg * mass, 1)
    return {
        "kcal": round(protein_g * 4 + carb_g * 4 + fat_g * 9, 0),
        "protein_g": protein_g,
        "carb_g": carb_g,
        "fat_g": fat_g,
        "timing": list(draft.timing),
        "hydration_l": draft.hydration_l,
        "caffeine_mg_max": draft.caffeine_mg_max,
    }
