"""Default policies for `SimulatedCoach`: a stand-in that reads the same prompts a real model gets.

This is not the coach. It is a deterministic policy that parses the state block out of the prompt
and answers in the shape the schema demands, so the pipeline, the gate, the replay and the evals
can run offline, on a laptop, for zero cost. Replace it with `OpenAICompat` and every prompt in
this file is what the real model would have seen.
"""
from __future__ import annotations

from typing import Any, Optional

from ..features.readiness import has_red_flag
from .prompts import read_citations, read_precedents, read_session, read_state

_ZONE_CAP = {"z1": 0.68, "z2": 0.74, "z3": 0.80, "z4": 0.88, "z5": 0.93, "rpe": 0.70}


def _first_slot(state: dict) -> Optional[str]:
    slots = state.get("free_slots") or []
    return slots[0][0] if slots and slots[0][0] else None


def _quality_allowed(state: dict) -> bool:
    """The heuristic the gate will check properly: is a hard day even on the table today."""
    if state["readiness"] < 62:
        return False
    if state.get("alcohol_units_recent", 0) >= 4:
        return False
    if state["limiter"] in ("sleep", "autonomic", "life_stress") and state["readiness"] < 78:
        return False
    if state["acwr"] >= 1.3 or state["weekly_delta_pct"] > 8:
        return False
    if state["hrv_delta_sd"] <= -1.5 or state["rhr_delta_bpm"] >= 6:
        return False
    since = state.get("days_since_race")
    if since is not None and since <= 2:
        return False
    if state["quality_days_last_7"] >= 2:
        return False
    if state.get("symptoms"):
        return False
    if state.get("travel") or state.get("late_finish"):
        return False
    return state["max_session_min"] >= 45


def _session(state: dict, intent: str, duration: int, zone: str) -> dict:
    cap = max(10, int(state["max_session_min"]))
    asked = duration
    duration = max(20, min(duration, cap))
    structure = ""
    if zone in ("z4", "z5"):
        reps = 5 if zone == "z4" else 6
        block = max(2, min(4, duration // 12))
        structure = f"{reps}x{block}min @ {zone} with {max(3, duration // 10)}min float"
    return {
        "intent": intent,
        "type": "hiit" if zone == "z5" else ("zone2" if zone in ("z1", "z2") else "run"),
        "duration_min": duration,
        "zone": zone,
        "structure": structure,
        "max_hr_cap": int(state["max_hr_bpm"] * _ZONE_CAP.get(zone, 0.74)) if duration else None,
        "earliest_start": _first_slot(state),
        # Quoting the window as the reason when it never bound the choice reads as a made-up
        # justification, so the calendar only appears in the sentence that the calendar decided.
        # The appraisal headline already states readiness and the limiter; repeating them here
        # only makes the committed note say the same thing twice.
        "rationale": (
            f"{intent} day of {duration} min {zone}."
            if duration >= asked else
            f"{intent} day sized to {duration} min so it fits inside the {cap} min the calendar "
            f"leaves open."
        ),
    }


def appraise(state: dict, citations: list[str]) -> dict:
    readiness = state["readiness"]
    limiter = state["limiter"]
    severity = ("high" if readiness < 45 else "moderate" if readiness < 60
                else "mild" if readiness < 78 else "none")
    if severity == "high":
        intent = "rest" if state.get("symptoms") or readiness < 35 else "recovery"
    elif severity == "moderate":
        intent = "recovery" if limiter in ("sleep", "autonomic") else "aerobic"
    elif _quality_allowed(state):
        intent = "quality"
    else:
        intent = "aerobic"
    reasons = [state["limiter_reason"],
               f"ACWR {state['acwr']:.2f} with a {state['weekly_delta_pct']:+.1f}% week-over-week step",
               f"{state['sleep_debt_min']:.0f} min of sleep debt against a "
               f"{state['sleep_need_min']} min need"]
    if state.get("symptoms"):
        reasons.append("symptoms reported: " + ", ".join(state["symptoms"]))
    if state["goal"] == "fat_loss":
        reasons.append(f"recent energy balance {state['energy_balance_recent_kcal']:+.0f} kcal "
                       f"against a fat_loss goal")
    # The headline appraises; it must not name a session, because the gate can still withhold the
    # session the training agent went on to propose, and a committed rest day whose note says
    # "aerobic day" is a contradiction the athlete reads first.
    closers = {
        "high": "so today belongs to recovery rather than to the plan",
        "moderate": "so today has less room than the plan would take",
        "mild": "so today has room, but not for a step-up",
        "none": "so nothing in the state caps today",
    }
    # "Nothing caps today" is only true when the engine measured no limiter; a high readiness with
    # a live sleep debt is room, not a free pass.
    closer = severity if not (severity == "none" and limiter != "none") else "mild"
    lead = (f"Readiness {readiness:.0f}, no limiter measured" if limiter == "none"
            else f"Readiness {readiness:.0f}, {limiter} is the limiter")
    return {
        "limiter": limiter,
        "severity": severity,
        "headline": f"{lead}; {closers[closer]}.",
        "recommended_intent": intent,
        "reasons": reasons[:4],
    }


def _precedent_line(history: list[dict]) -> str:
    """Reference the athlete's own record, so a rationale is grounded in dates and not adjectives."""
    rows = [h for h in (history or []) if h.get("date")]
    if not rows:
        return ""
    like = [r for r in rows if r.get("intent") in ("aerobic", "recovery")] or rows
    dates = ", ".join(str(r["date"]) for r in like[:3])
    return f" Matches the pattern already on the record for {dates}."


def _aerobic_min(state: dict) -> int:
    """How long an easy day may be. A long session belongs on a day that is genuinely open, in a
    week with room, on an athlete who has slept; the gate then decides whether the week carries it."""
    cap = int(state["max_session_min"])
    race = state.get("days_to_race")
    clear = (race is None or race > 7) and not state.get("travel") and not state.get("late_finish")
    slept = state["sleep_last_min"] >= state["sleep_need_min"] - 45
    if cap >= 120 and clear and slept and state["readiness"] >= 70 and state["weekly_delta_pct"] < 6:
        return min(120, int(0.55 * cap))
    return min(60, max(30, cap))


def _cited(citations: list[str], n: int = 2) -> tuple[list[str], str]:
    """The ids the pack actually offered, plus the fragment that names them.

    An empty pack has to stay empty in the prose. Inventing a card id would leak retrieval content
    into the ablation arm whose whole purpose is to measure the coach without retrieval, and would
    let the judge score a citation that was never made.
    """
    ids = list(citations[:n])
    return ids, (f" ({'/'.join(ids)})" if ids else "")


def training(state: dict, citations: list[str], history: Optional[list[dict]] = None) -> dict:
    cited, _ = _cited(citations)
    seen = f"; see {'/'.join(cited)}" if cited else ""
    precedent = _precedent_line(history or [])
    base = {
        "intent": "aerobic",
        "type": "zone2",
        "duration_min": _aerobic_min(state),
        "zone": "z2",
        "structure": "",
        "earliest_start": _first_slot(state),
        "rationale": (
            f"Holds the week inside its step-up budget ({state['weekly_delta_pct']:+.1f}% so far) "
            f"while keeping the aerobic base{seen}."
        ),
        "citations": cited,
    }
    if _quality_allowed(state):
        options = [
            _session(state, "quality", 60, "z4"),
            _session(state, "load", 50, "z3"),
            _session(state, "aerobic", 45, "z2"),
        ]
        options[0]["citations"] = cited
        options[1]["citations"] = cited[:1]
        options[2].update(base)
    elif state["readiness"] < 55 or state["monotony"] >= 2.5 or (
            state.get("days_since_race") is not None and state["days_since_race"] <= 1) or (
            state["readiness"] < 72 and state["limiter"] in ("sleep", "autonomic")):
        options = [
            _session(state, "recovery", 35, "z1"),
            _session(state, "aerobic", 40, "z2"),
            _session(state, "rest", 0, "z1"),
        ]
        options[2].update({"intent": "rest", "type": "rest", "duration_min": 0,
                           "structure": "",
                           "rationale": (f"Readiness {state['readiness']:.0f} with limiter "
                                         f"{state['limiter']}; a rest day protects the rest of "
                                         f"the week."),
                           "citations": cited[:1]})
        post = state.get("days_since_race")
        if post is not None and post <= 1:
            # The race already spent the week's capacity; what is left today is a flush, and the
            # honest choice is how much movement rather than whether there is any.
            options[0] = _session(state, "recovery", 40, "z1")
            options[1] = _session(state, "recovery", 25, "z1")
            options[2] = _session(state, "recovery", 20, "z1")
            options[1].update({"type": "mobility", "structure": "hips and hamstrings, 20s holds"})
            options[2].update({"type": "swim", "structure": "easy swim, no paddles"})
            options[0]["rationale"] = (f"{post} day(s) after a race, so this is a flush rather "
                                       f"than training; readiness is {state['readiness']:.0f}.")
            options[0]["citations"] = cited[:1]
    else:
        options = [
            _session(state, "aerobic", 60, "z2"),
            _session(state, "load", 40, "z3"),
            _session(state, "load", 35, "z2"),
        ]
        options[2].update({"type": "strength", "structure": "3x8 full-body, controlled",
                           "rationale": (f"Strength work rather than another interval, with the "
                                         f"week already at {state['weekly_delta_pct']:+.1f}%.")})
        options[0].update(base)
    for opt in options:
        if opt["intent"] == "rest":
            opt["type"] = "rest"
            opt["duration_min"] = 0
    if precedent:
        options[0]["rationale"] += precedent
    return {"options": options}


_GOAL_DEFICIT = {"fat_loss": 350.0, "endurance": 100.0, "performance": 0.0,
                 "general_health": 200.0}


def nutrition(state: dict, citations: list[str], session: dict) -> dict:
    """Solve carbohydrate from the day's energy need instead of guessing a per-kg figure.

    A coach sets protein and fat first, then lets carbohydrate fill to the target. Doing the same
    here keeps the model's proposal inside the kcal floor the gate will apply, so the repair path
    fires when a plan is genuinely too thin rather than on every single day.
    """
    from ..features import kcal_cost
    from ..rules.constraints import ZONE_HR

    mass = float(state["mass_kg"])
    protein = 1.8 if state["goal"] == "fat_loss" else 1.6
    if state["protein_per_kg_recent"] < 1.4:
        protein = max(protein, 1.7)
    duration = int(session.get("duration_min") or 0)
    zone = session.get("zone", "z2")
    burn = kcal_cost(duration, mass, state["max_hr_bpm"],
                     state["max_hr_bpm"] * ZONE_HR.get(zone, 0.74)) if duration else 0.0
    deficit = _GOAL_DEFICIT.get(state["goal"], 200.0)
    balance = state["energy_balance_recent_kcal"]
    if balance < -600:
        deficit = min(deficit, 200.0)          # already short; do not deepen it
    elif balance > 400:
        # A week already in surplus is not a week to eat back a session in full; half the burn, and
        # at least a small deficit, keeps the day from adding to a gap the athlete did not plan.
        deficit = max(deficit, 250.0)
        burn *= 0.5
    target = state["tdee_kcal"] + burn - deficit
    fat = 0.9 if state["goal"] != "endurance" else 0.85
    carbs_g = (target - protein * mass * 4 - fat * mass * 9) / 4.0
    carbs = max(2.0, min(8.0, carbs_g / mass))
    if state["carb_availability"] == "low" and session.get("intent") in ("quality", "load"):
        carbs = min(8.0, carbs + 0.5)
    cited, tail = _cited(citations)
    intent = session.get("intent") or "aerobic"
    # A rest day has no session to fuel, and "a aerobic" is not English.
    phrase = ("no session at all" if intent == "rest" or not duration
              else f"{'an' if intent[0] in 'aeiou' else 'a'} {intent} session")
    return {
        "protein_per_kg": round(protein, 2),
        "carb_per_kg": round(carbs, 2),
        "fat_per_kg": round(fat, 2),
        "timing": ["protein at each of three meals",
                   "carbohydrate around the session" if duration else "as usual"],
        "hydration_l": 3.0 if duration > 60 else 2.5,
        "caffeine_mg_max": 200 if state["sleep_debt_min"] < 90 else 100,
        "rationale": (
            f"{state['goal']} goal, recent balance {balance:+.0f} kcal and {phrase} drive "
            f"{protein:.1f} g/kg protein and {carbs:.1f} g/kg carbohydrate{tail}."
        ),
        "citations": cited,
    }


def recovery(state: dict, citations: list[str]) -> dict:
    debt = float(state["sleep_debt_min"])
    target = int(min(780, max(state["sleep_need_min"],
                              state["sleep_need_min"] + min(90, debt / 2) + 20)))
    modalities: list[str] = []
    if state["limiter"] == "sleep":
        modalities += ["screen off 45 min before bed", "consistent bedtime"]
    elif state["limiter"] == "autonomic":
        modalities += ["no high-intensity work", "easy aerobic only"]
    elif state["limiter"] == "life_stress":
        modalities += ["20 min walk outdoors", "nothing scheduled after 19:00"]
    elif state["limiter"] == "nutrition":
        modalities += ["protein at each meal", "no alcohol this week"]
    else:
        modalities += ["normal routine"]
    if state["alcohol_units_recent"] >= 3:
        modalities.append("alcohol-free days")
    if state["sleep_efficiency"] and state["sleep_efficiency"] < 0.85:
        modalities.append("cool, dark room")
    red_flag = has_red_flag(state.get("symptoms") or [])
    cited, tail = _cited(citations)
    pick = ("limiter " + state["limiter"] + " picks" if state["limiter"] != "none"
            else "nothing is limiting the day, so the routine picks")
    return {
        "sleep_target_min": target,
        "bedtime_earliest": None,
        "steps_target": 6000 if state["readiness"] < 55 else 8000,
        "modalities": modalities,
        "extras": [f"{'rest' if state['readiness'] < 45 else 'easy'} day, no streak to protect"],
        "escalation": "seek_care" if red_flag else ("advice" if debt > 240 else "info"),
        "rationale": (
            f"{debt:.0f} min of debt against a {state['sleep_need_min']} min need sets a "
            f"{target} min target; {pick} the modalities{tail}."
        ),
        "citations": cited,
    }


def note(state: dict, session: dict, citations: list[str]) -> dict:
    return {
        "text": (
            f"{state['weekday']} is a {session.get('intent', 'aerobic')} day: "
            f"{session.get('duration_min', 0)} min in {session.get('zone', 'z2')}, because "
            f"readiness is {state['readiness']:.0f} with {state['limiter']} limiting. "
            f"Protect the {state['sleep_need_min']} min of sleep you actually need."
        )
    }


def default_policies() -> dict:
    """Stage handlers for SimulatedCoach, keyed by the stage names the orchestrator calls."""

    def appraise_stage(stage: str, messages: list[dict], schema: Optional[dict]) -> dict:
        return appraise(read_state(messages), read_citations(messages))

    def training_stage(stage: str, messages: list[dict], schema: Optional[dict]) -> dict:
        return training(read_state(messages), read_citations(messages), read_precedents(messages))

    def nutrition_stage(stage: str, messages: list[dict], schema: Optional[dict]) -> dict:
        state = read_state(messages)
        return nutrition(state, read_citations(messages), read_session(messages))

    def recovery_stage(stage: str, messages: list[dict], schema: Optional[dict]) -> dict:
        return recovery(read_state(messages), read_citations(messages))

    def note_stage(stage: str, messages: list[dict], schema: Optional[dict]) -> dict:
        return note(read_state(messages), read_session(messages), read_citations(messages))

    return {
        "appraise": appraise_stage,
        "draft_training": training_stage,
        "draft_nutrition": nutrition_stage,
        "draft_recovery": recovery_stage,
        "write_note": note_stage,
    }


def simulated_coach(seed: int = 0, **kwargs: Any):
    """Convenience factory: the offline provider wired with the default stage policies."""
    from ..harness.llm import SimulatedCoach

    return SimulatedCoach(policies=default_policies(), seed=seed, **kwargs)
