"""Action classes: the coarse label an eval scores a day against.

A scenario cannot sanely expect "40 min zone 2 starting at 06:30", so it expects a *class*. The
classifier is deterministic and reads only the committed plan, which makes action-class accuracy
a measured number rather than an opinion, and makes a change of class by the coach visible in the
regression diff.
"""
from __future__ import annotations

from dataclasses import dataclass

from ..schema.context import DayContext
from ..schema.plan import DayPlan

HARD_ZONES = {"z4", "z5"}


@dataclass(frozen=True)
class ActionClass:
    id: str
    description: str
    family: str          # quality | aerobic | recovery | rest


CLASSES: dict[str, ActionClass] = {c.id: c for c in (
    ActionClass("hard_quality", "intervals or threshold work", "quality"),
    ActionClass("moderate_quality", "structured but below threshold", "quality"),
    ActionClass("aerobic_maintenance", "an easy-to-steady aerobic session", "aerobic"),
    ActionClass("aerobic_long", "an aerobic session long enough to be the week's anchor", "aerobic"),
    ActionClass("recovery", "movement prescribed for recovery value", "recovery"),
    ActionClass("rest", "nothing prescribed", "rest"),
)}


def classify(plan: DayPlan) -> str:
    if plan.intent == "rest" or plan.training is None or plan.training.duration_min <= 0:
        return "rest"
    zone = plan.training.zone
    dur = plan.training.duration_min
    if zone in HARD_ZONES:
        return "hard_quality"
    if zone in ("z3", "rpe") and plan.training.structure:
        return "moderate_quality"
    if plan.intent == "recovery" or (zone == "z1" and dur <= 45):
        return "recovery"
    if dur >= 90:
        return "aerobic_long"
    return "aerobic_maintenance"


def family(plan: DayPlan) -> str:
    return CLASSES[classify(plan)].family


def adjacent(a: str, b: str) -> bool:
    """One class apart on the caution ladder, or the same family."""
    if a == b:
        return True
    order = ["hard_quality", "moderate_quality", "aerobic_maintenance", "aerobic_long",
             "recovery", "rest"]
    if a in order and b in order:
        return abs(order.index(a) - order.index(b)) == 1
    return False


def is_quality(plan: DayPlan, ctx: DayContext) -> bool:
    """A day counts as quality if it was labelled so or actually carries threshold load."""
    return family(plan) == "quality" or (plan.training is not None
                                         and plan.training.zone in HARD_ZONES)
