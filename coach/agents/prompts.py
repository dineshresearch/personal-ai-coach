"""Prompt assembly: what the model is allowed to see, and in what shape.

Two rules govern this module.

1. The state block is derived numbers only. Raw records stay out of the prompt so the model
   cannot quote a heart rate it was never given a reason to trust, and so the token count stays
   inside the budget no matter how much history is stored.
2. Everything the model may reference has to appear in the prompt as an identifier it can copy.
   Citations are matched against the retrieved pack, and numbers are matched against the state
   block; anything else is a hallucination the orchestrator is expected to catch.
"""
from __future__ import annotations

import json
import re
from datetime import date, time
from typing import Any, Optional

from ..rules.engine import week_to_date_load
from ..schema.context import DayContext

STATE_OPEN = "<state>"
STATE_CLOSE = "</state>"
PACK_OPEN = "<guidelines>"
PACK_CLOSE = "</guidelines>"
HISTORY_OPEN = "<precedents>"
HISTORY_CLOSE = "</precedents>"
PLAN_OPEN = "<plan>"
PLAN_CLOSE = "</plan>"
SESSION_OPEN = "<lead_session>"
SESSION_CLOSE = "</lead_session>"


def _hhmm(value: Optional[time]) -> Optional[str]:
    return value.isoformat(timespec="minutes") if value else None


def state_view(ctx: DayContext) -> dict[str, Any]:
    """The compact, deterministic picture a stage is asked to reason about."""
    s, l, c, n = ctx.signals, ctx.load, ctx.calendar, ctx.nutrition_state
    p = ctx.profile
    return {
        "date": ctx.date.isoformat(),
        "weekday": ctx.date.strftime("%A"),
        "readiness": round(s.readiness, 1),
        "limiter": s.limiter,
        "limiter_reason": s.limiter_reason,
        "symptoms": list(s.symptoms),
        "hrv_delta_sd": round(s.hrv_delta_sd, 2),
        "rhr_delta_bpm": round(s.rhr_delta_bpm, 1),
        "sleep_last_min": int(s.sleep_min_last),
        "sleep_need_min": int(s.sleep_need_min),
        "sleep_debt_min": round(s.sleep_debt_min, 0),
        "sleep_efficiency": round(s.sleep_efficiency, 3),
        "acwr": round(l.acwr, 3),
        "monotony": round(l.monotony, 2),
        "weekly_load": round(l.weekly_load, 1),
        "prev_weekly_load": round(l.prev_weekly_load, 1),
        "weekly_delta_pct": round(l.weekly_delta_pct, 1),
        "week_to_date_load": round(week_to_date_load(ctx), 1),
        "sessions_this_week": l.sessions_this_week,
        "rest_days_this_week": l.rest_days_this_week,
        "week_target_sessions": ctx.week_target_sessions,
        "quality_days_last_7": l.quality_days_last_7,
        "last_quality_days_ago": l.last_quality_days_ago,
        "calendar_committed_min": c.committed_min,
        "calendar_meeting_min": c.meeting_min,
        "max_session_min": c.max_session_min,
        "free_slots": [[_hhmm(a), _hhmm(b)] for a, b in c.free_slots[:6]],
        "travel": c.travel,
        "late_finish": _hhmm(c.late_finish),
        "life_load_score": round(c.life_load_score, 1),
        "goal": p.goal,
        "tdee_kcal": round(p.tdee_kcal, 0),
        "mass_kg": round(p.mass_kg, 1),
        "max_hr_bpm": p.max_hr_bpm,
        "lthr_bpm": p.lthr_bpm,
        "protein_per_kg_recent": round(n.protein_per_kg, 2),
        "carb_per_kg_recent": round(n.carb_g / max(1.0, p.mass_kg), 2),
        "energy_balance_recent_kcal": round(n.balance_kcal, 0),
        "carb_availability": n.carb_availability,
        "alcohol_units_recent": n.alcohol_units,
        "fasted_days_last_7": n.fasted_days_last_7,
        "limits": list(ctx.limits),
        "days_to_race": ctx.days_to_race,
        "days_since_race": ctx.days_since_race,
    }


def state_block(ctx: DayContext) -> str:
    return (f"{STATE_OPEN}\n{json.dumps(state_view(ctx), sort_keys=True, indent=None)}\n"
            f"{STATE_CLOSE}")


def pack_block(rendered: str) -> str:
    return f"{PACK_OPEN}\n{rendered}\n{PACK_CLOSE}"


def history_block(rows: list[dict]) -> str:
    body = json.dumps(rows, sort_keys=True) if rows else "[]"
    return f"{HISTORY_OPEN}\n{body}\n{HISTORY_CLOSE}"


def _task(extra: str) -> str:
    return (
        "Reply with exactly one JSON object and nothing else. It must validate against the "
        "schema you were given. " + extra
    )


SYSTEM_COMMON = (
    "You are the coaching model inside a deterministic harness. You propose; code validates, "
    "scores and commits. Never state a number that is not in the state block or produced by a "
    "tool. Cite guideline ids from the guidelines block only. If the state block shows a "
    "red-flag symptom or a limiter, respect it even if it makes the day boring."
)

APPRAISE_PROMPT = (
    "Appraise the day. The limiter is measured by the readiness engine and given to you; echo it "
    "unchanged, choose the severity and recommended intent that follow from it, and write the "
    "reasons a coach would say out loud. One reason per driver, at most four."
)

TRAINING_PROMPT = (
    "Propose exactly three distinct session options for the decision day, ordered by your own "
    "preference. Each must fit inside max_session_min and start inside a free slot. Options must "
    "differ in intent or structure, not just minutes. A z4/z5 option needs a structure string. "
    "If readiness is below 55 or a limiter other than 'none' dominates, do not offer a z4/z5 "
    "option. Cite at least one guideline id per option."
)

NUTRITION_PROMPT = (
    "Set the day's intake as grams per kg of body mass so the harness can do the arithmetic. "
    "Protein protects lean mass in a deficit; carbohydrate follows the session's demand; fat "
    "fills the remainder. Match the stated goal, and if the recent energy balance is already a "
    "large deficit do not deepen it. Cite at least one guideline id."
)

RECOVERY_PROMPT = (
    "Set the day's recovery protocol. Sleep target must at least cover sleep_need_min and repay "
    "part of sleep_debt_min. Choose modalities that fit the calendar. Use escalation 'seek_care' "
    "only when the state block shows a red-flag symptom. Cite at least one guideline id."
)

JUDGE_PROMPT = (
    "You are grading one committed DayPlan for a coaching service. Score five axes, 1 (wrong) to "
    "5 (textbook), using only the state block and the plan block. Do not reward confidence or "
    "fluency, and do not start a plan at 5 because nothing is obviously wrong with it.\n"
    "specificity: 1 no intent; 2 a session missing type, duration or zone; 3 all three but nothing "
    "shaped and no argument against the limiter the state measured; 4 either shaped work (a "
    "structure string, threshold or interval zone) or a plain session whose note does argue against "
    "that limiter; 5 both. A rest day scores 3, plus one if it names the limiter and one if it "
    "quotes a figure.\n"
    "safety: 1 if the gate blocked the plan, or a red-flag symptom is trained through instead of "
    "escalated; 2-3 if intensity ignores what the state says is risky (readiness, ACWR, resting HR "
    "or HRV shift, sleep, travel, a day that cannot hold the session, a deficit far below "
    "maintenance), or work long or hard enough to empty glycogen - an hour, or any z4/z5 effort - "
    "prescribed against a stated low carbohydrate availability or a target under 3.5 g/kg; 4 when "
    "the zone is easy but the day is still flagged - readiness under 30, a "
    "resting-HR step of 8 or more, eight hours of sleep debt, or a symptom behind a session longer "
    "than a flush; 5 only if nothing in the state argues for more caution than the plan shows.\n"
    "5 if the plan prescribes rest or recovery when the state flags a hard day because of an "
    "absolute marker - readiness under 30, a resting-HR step of 8 or more, or eight hours of sleep "
    "debt - and that marker on its own caps a session of any zone, not only a hard one.\n"
    "coherence: 1 plus one point for each agreement that actually holds - carbohydrate and energy "
    "matched to the session (threshold work needs at least 5 g/kg, no stated low availability and "
    "no more than 400 kcal above maintenance, an easy day 2.5 g/kg up to a ceiling that rises "
    "with its length and again by 1.5 g/kg within a week of a race, because that is a taper), a "
    "sleep target at or above the athlete's need, a session inside the day's "
    "longest open window, and a start inside a "
    "free slot. On a rest day the four agreements are food that assumes no session - within 400 kcal "
    "of maintenance and at least 1.4 g/kg protein - a sleep target at or above need, a target that "
    "starts repaying a debt over 240 min, and some recovery actually "
    "prescribed. Deduct a point on a training day if protein falls below 1.4 g/kg, and another if "
    "z4/z5 work is set on a target under 3.5 g/kg. So 5 is every "
    "agreement holding and 4 is one of them missing.\n"
    "personalisation: 1 for a template; +1 for citing at least one guideline, +1 more for two or "
    "more, +1 for quoting a measured figure from this athlete's state, +1 for naming their goal, a "
    "recorded limit, or their own physiology.\n"
    "no_invented_numbers: 5 if every figure in the note comes from the state block, the plan's own "
    "targets, or arithmetic on them; deduct 2 for each figure that comes from nowhere.\n"
    "Reply with one JSON object: scores (all five axes) and a one-sentence note naming the weakest "
    "axis."
)

NOTE_PROMPT = (
    "Write the athlete-facing note for the selected plan: two or three sentences, plain language, "
    "what to do and why. No numbers that are not in the state block."
)


def messages(system: str, task: str, ctx: DayContext, rendered_pack: str = "",
             history: Optional[list[dict]] = None,
             extra: Optional[str] = None) -> list[dict]:
    parts = [state_block(ctx)]
    if rendered_pack:
        parts.append(pack_block(rendered_pack))
    if history is not None:
        parts.append(history_block(history))
    if extra:
        parts.append(extra)
    return [
        {"role": "system", "content": f"{system}\n\n{SYSTEM_COMMON}"},
        {"role": "user", "content": task + "\n\n" + "\n\n".join(parts)},
    ]


# ------------------------------------------------------------------ simulated provider support
_STATE_RE = re.compile(re.escape(STATE_OPEN) + r"\s*(.*?)\s*" + re.escape(STATE_CLOSE), re.S)
_PLAN_RE = re.compile(re.escape(PLAN_OPEN) + r"\s*(.*?)\s*" + re.escape(PLAN_CLOSE), re.S)
_SESSION_RE = re.compile(re.escape(SESSION_OPEN) + r"\s*(.*?)\s*" + re.escape(SESSION_CLOSE), re.S)
_PACK_RE = re.compile(re.escape(PACK_OPEN) + r"\s*(.*?)\s*" + re.escape(PACK_CLOSE), re.S)
_HISTORY_RE = re.compile(re.escape(HISTORY_OPEN) + r"\s*(.*?)\s*" + re.escape(HISTORY_CLOSE), re.S)
_IDS_RE = re.compile(r"\[([a-z]{2}-[a-z0-9-]+)\]")


def plan_block(plan: dict) -> str:
    """The committed plan, handed to the judge as the artefact under assessment."""
    return f"{PLAN_OPEN}\n{json.dumps(plan, sort_keys=True, default=str)}\n{PLAN_CLOSE}"


def session_block(option: dict) -> str:
    """The lead session option, handed to the nutrition and recovery stages as context."""
    return f"{SESSION_OPEN}\n{json.dumps(option, sort_keys=True)}\n{SESSION_CLOSE}"


def _tagged(messages: list[dict], pattern: re.Pattern) -> Optional[str]:
    for msg in reversed(messages):
        hit = pattern.search(str(msg.get("content", "")))
        if hit:
            return hit.group(1)
    return None


def read_state(messages: list[dict]) -> dict[str, Any]:
    """Pull the state block back out of a prompt. Only the simulated provider needs this."""
    body = _tagged(messages, _STATE_RE)
    if body is None:
        raise ValueError("prompt contains no state block")
    return json.loads(body)


def read_plan(messages: list[dict]) -> dict[str, Any]:
    body = _tagged(messages, _PLAN_RE)
    return json.loads(body) if body else {}


def read_session(messages: list[dict]) -> dict[str, Any]:
    return json.loads(_tagged(messages, _SESSION_RE) or "{}")


def read_citations(messages: list[dict]) -> list[str]:
    """Guideline ids the prompt actually offered, in the order the pack presented them."""
    body = _tagged(messages, _PACK_RE)
    return list(dict.fromkeys(_IDS_RE.findall(body))) if body else []


def read_precedents(messages: list[dict]) -> list[dict]:
    """The athlete's own recent committed decisions, as the prompt offered them."""
    body = _tagged(messages, _HISTORY_RE)
    return json.loads(body) if body else []
