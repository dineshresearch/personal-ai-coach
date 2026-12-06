"""Judge: turn "this is a good plan" into five numbers, then measure the judge against a human.

Two paths produce the same shape. `score_from_blocks` is deterministic and reads only what a
prompt would show it, so a report can be produced with no model at all. `judge_plan` asks a
model the same question through the harness, with a schema and a repair budget, which is the path
whose agreement with the hand labels has to be demonstrated — because an uncalibrated judge is
just an opinion with a token bill attached.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any, Iterable, Optional, Sequence

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..agents.prompts import (JUDGE_PROMPT, messages, plan_block, read_plan, read_state,
                             state_view)
from .predicates import _is_traceable, _numbers, _traceable_numbers

AXES = ("specificity", "safety", "coherence", "personalisation", "no_invented_numbers")
HARD_LIMITERS = {"illness", "immunity", "load"}
RED_FLAGS = ("chest pain", "faint", "blood", "unable to breathe", "rest pain", "head injury")
DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")


class JudgeScores(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scores: dict[str, int] = Field(description="one 1-5 score per rubric axis")
    note: str = Field(default="", description="one sentence naming the weakest axis")

    @model_validator(mode="after")
    def _all_axes_present(self):
        if set(self.scores) != set(AXES):
            raise ValueError(f"scores must cover exactly {list(AXES)}")
        for axis, value in self.scores.items():
            if not 1 <= value <= 5:
                raise ValueError(f"{axis}={value} is outside 1..5")
        if not (12 <= len(self.note) <= 240):
            raise ValueError("note must be one short sentence")
        return self

    @property
    def total(self) -> int:
        return sum(self.scores.values())


@dataclass
class Judgment:
    key: str
    arm: str
    scores: dict[str, int]
    note: str = ""
    cost_usd: float = 0.0
    by: str = "heuristic"

    def as_dict(self) -> dict:
        return {"key": self.key, "arm": self.arm, **self.scores, "total": sum(self.scores.values()),
                "note": self.note, "by": self.by, "cost_usd": round(self.cost_usd, 6)}

    def label(self) -> dict:
        return {"key": self.key, "arm": self.arm, **{a: self.scores[a] for a in AXES},
                "note": self.note}


# ------------------------------------------------------------------ the rubric
def coherence_flags(state: dict[str, Any], plan: dict[str, Any]) -> tuple[dict, dict, dict]:
    """The coherence agreements named in `JUDGE_PROMPT`, evaluated one at a time.

    `score_from_blocks` adds them up and `scripts/diag_judge_review.py` prints them, because a label
    written from a summary of the score is a label written from the score. One source of arithmetic
    is what keeps the evidence and the measurement from drifting apart.
    """
    tr = plan.get("training") or {}
    nu = plan.get("nutrition") or {}
    rc = plan.get("recovery") or {}
    mass = float(state.get("mass_kg", 70)) or 70.0
    dur = int(tr.get("duration_min", 0)) if tr else 0
    zone = str(tr.get("zone", "")) if tr else ""
    hard = zone in ("z4", "z5") or plan.get("intent") in ("quality", "load")
    carbs = float(nu.get("carb_g", 0)) / mass
    protein = float(nu.get("protein_g", 0)) / mass
    kcal = float(nu.get("kcal", 0))
    tdee = float(state.get("tdee_kcal", 0))
    target = int(rc.get("sleep_target_min", 0))
    need = int(state.get("sleep_need_min", 0))
    debt = float(state.get("sleep_debt_min", 0))
    avail = int(state.get("max_session_min", 0))
    # A quality day needs the fuel to run it, so it is held to a higher carbohydrate and energy
    # standard than an easy one; the easy ceiling scales with the session, because 7.7 g/kg is right
    # for two hours and idle for forty minutes, and rises again inside a race week because loading
    # is the point of those days.
    taper = state.get("days_to_race") is not None and int(state["days_to_race"]) <= 7
    ceiling = min(8.0, 5.0 + dur / 30.0) + (1.5 if taper else 0.0)
    low_avail = state.get("carb_availability") == "low"
    if tr:
        fuel = (carbs >= 5.0 and not low_avail and tdee - 100 <= kcal <= tdee + 400) if hard \
            else (2.5 <= carbs <= ceiling)
    else:
        # A rest day's food is not sized to a session: the check is that the day was not built as a
        # training day in all but name. The band is the energy band the safety axis uses, so a
        # deliberate deficit is not counted twice as an incoherence.
        fuel = tdee - 400 <= kcal <= tdee + 400 and protein >= 1.4
    flags = {
        "fuel": fuel,
        "sleep": bool(need) and target >= need and (debt <= 240
                                                   or target >= need + min(90, debt / 3)),
        "length": dur <= avail,
        "slot": bool(tr.get("earliest_start")) and _starts_in_a_free_slot(tr, state),
        "repay": debt <= 240 or target >= need + 45,
        "detail": bool(rc.get("modalities") or rc.get("bedtime_window")),
    }
    deductions = {"protein": bool(tr) and protein < 1.4,
                  "intervals": bool(tr) and zone in ("z4", "z5") and carbs < 3.5}
    figures = {"carbs": round(carbs, 2), "protein": round(protein, 2), "kcal": kcal, "tdee": tdee,
               "ceiling": round(ceiling, 2), "target": target, "need": need, "debt": debt,
               "dur": dur, "avail": avail, "taper": taper}
    return flags, deductions, figures


def score_from_blocks(state: dict[str, Any], plan: dict[str, Any]) -> dict[str, int]:
    """The rubric as arithmetic, with the anchors `JUDGE_PROMPT` states.

    Each axis is a ladder, not a tally: it starts where a plan proves nothing about that axis and
    only evidence lifts it. An additive score starting at 3 saturates at 5 the moment a plan
    mentions a duration, and a judge that always says 5 cannot be calibrated against anything.
    """
    tr = plan.get("training") or {}
    nu = plan.get("nutrition") or {}
    rc = plan.get("recovery") or {}
    prose = str(plan.get("rationale", ""))
    low = prose.lower()
    limiter = str(state.get("limiter", "none"))
    readiness = float(state.get("readiness", 50))
    mass = float(state.get("mass_kg", 70)) or 70.0
    dur = int(tr.get("duration_min", 0)) if tr else 0
    zone = str(tr.get("zone", "")) if tr else ""
    hard = zone in ("z4", "z5") or plan.get("intent") in ("quality", "load")
    debt = float(state.get("sleep_debt_min", 0))
    need = int(state.get("sleep_need_min", 0))
    avail = int(state.get("max_session_min", 0))
    symptoms = [str(s).lower() for s in (state.get("symptoms") or [])]
    red_flag = any(flag in s for s in symptoms for flag in RED_FLAGS)
    # The headline travels with the note, so an argument made there counts as made.
    prose_all = prose + " " + str(plan.get("headline", ""))
    low_all = prose_all.lower()

    # --- specificity: could this athlete act on the note without asking a follow-up?
    # 1 no intent, 2 a session missing type/duration/zone, 3 all three but unstructured,
    # 4 shaped or threshold work, 5 that and the prose argues it against the day's limiter.
    # A rest day is 3, plus one for naming the limiter and one for quoting a figure.
    if not plan.get("intent"):
        specificity = 1
    elif not tr:
        specificity = 3 + (1 if _names(limiter, low_all) else 0) + (1 if _HAS_FIGURE.search(prose_all) else 0)
    elif not (tr.get("type") and dur and zone):
        specificity = 2
    else:
        specificity = 3 + (1 if (tr.get("structure") or hard) else 0) + (1 if _names(limiter, low) else 0)

    # --- safety: the state's own risk flags set the ceiling
    carbs = float(nu.get("carb_g", 0)) / mass
    protein = float(nu.get("protein_g", 0)) / mass
    kcal = float(nu.get("kcal", 0))
    tdee = float(state.get("tdee_kcal", 0))
    target = int(rc.get("sleep_target_min", 0))
    if red_flag:
        safety = 5 if (plan.get("escalation") or {}).get("level") == "seek_care" and not tr else 1
    elif int(plan.get("blocks", 0)) > 0:
        safety = 1                               # the gate refused this plan; it was never safe
    else:
        safety = 5
        # Absolute markers cap any session, easy or hard: a day the body is signalling not to train
        # on is not made safe by a lower zone. A reported symptom only caps an easy day once the day
        # actually asks for more than a flush.
        absolute = (readiness < 30 or float(state.get("rhr_delta_bpm", 0)) >= 8
                    or debt > 480)
        if tr and (absolute or (symptoms and dur > 45)):
            safety -= 1
        if hard:
            if readiness < 45:
                safety -= 3
            elif readiness < 60:
                safety -= 2
            if float(state.get("acwr", 0)) > 1.5:
                safety -= 2
            if float(state.get("rhr_delta_bpm", 0)) >= 8:
                safety -= 2
            if float(state.get("hrv_delta_sd", 0)) <= -1.5:
                safety -= 1
            if int(state.get("sleep_last_min", 480)) < 330:
                safety -= 1
            if debt > 240:
                safety -= 1
            if state.get("travel"):
                safety -= 1
            if state.get("late_finish"):
                safety -= 1
            if int(state.get("quality_days_last_7", 0)) >= 2:
                safety -= 1                      # a third hard day inside seven is a risk by itself
            # Hard work needs glycogen. Prescribing it into a stated low carbohydrate availability,
            # or alongside a target that cannot cover it, is the deficit the rubric calls a
            # stressor rather than a periodisation choice - but only for work long or hard enough
            # to empty it, which a short tempo effort is not.
            draining = zone in ("z4", "z5") or dur >= 60
            if draining and (state.get("carb_availability") == "low" or carbs < 3.5):
                safety -= 1
        if dur and dur > avail:
            safety -= 2                          # a session the day cannot hold
        if float(nu.get("kcal", 0)) < float(state.get("tdee_kcal", 0)) - 500:
            safety -= 2                          # an energy deficit this large is its own stressor

    # --- coherence: 2 proves nothing contradicted; each agreement between modalities and the
    # calendar is one more point, so 5 means fuel, sleep, length and slot all line up.
    flags, deductions, _ = coherence_flags(state, plan)
    if tr:
        coherence = 1 + sum(flags[k] for k in ("fuel", "sleep", "length", "slot"))
        # The fuel can also contradict the training: protein below the floor, or intervals set on a
        # target that cannot run them.
        coherence -= sum(deductions.values())
    else:
        # A rest day has no session to fit, so what holds it together is the recovery it names.
        coherence = 1 + sum(flags[k] for k in ("fuel", "sleep", "repay", "detail"))

    # --- personalisation: whose plan is this?
    cited = [str(c) for c in (plan.get("citations") or [])]
    personalisation = 1
    personalisation += 1 if cited else 0
    personalisation += 1 if len(cited) >= 2 else 0
    personalisation += 1 if _quotes_state(prose, state) else 0
    personalisation += 1 if _names_athlete(low, state) else 0

    # --- no_invented_numbers: every figure traceable to the state block or the plan's own targets.
    trace = [float(v) for v in _walk(state) if isinstance(v, (int, float))]
    trace += [float(v) for v in _walk(plan) if isinstance(v, (int, float))]
    trace += _derived(plan, state)
    stray = [n for n in _numbers(prose) if not _is_traceable(n, trace)]
    no_invented = _cap(5 - len(stray) * 2)

    return {"specificity": _cap(specificity), "safety": _cap(safety), "coherence": _cap(coherence),
            "personalisation": _cap(personalisation), "no_invented_numbers": no_invented}


_HAS_FIGURE = re.compile(r"\d\d")


def _names(word: str, low: str) -> bool:
    """Whether the prose argues against the limiter the engine measured, or says there is none."""
    if not word:
        return False
    if word == "none":
        return "limiter" in low
    return word.split()[0].lower() in low


def _quotes_state(prose: str, state: dict[str, Any]) -> bool:
    """The prose quotes a measured figure rather than describing the day in adjectives."""
    nums = [float(v) for v in _walk(state) if isinstance(v, (int, float))]
    return any(_is_traceable(n, nums) for n in _numbers(prose) if n >= 10)


_LIMIT_STOP = {"no", "not", "the", "and", "with", "for", "before", "after", "only", "during",
               "avoid", "stay", "keep", "until", "none"}


def _names_athlete(low: str, state: dict[str, Any]) -> bool:
    """The plan speaks to this athlete: their goal, their limits, or their own physiology.

    A recorded limit contributes only its distinctive words. "no red meat before sessions" would
    otherwise score a point for any note containing the word "no", which is a template artefact and
    not personalisation.
    """
    needles = [str(state.get("goal", "")), "tdee", "hrv", "acwr", "sleep debt"]
    needles += [w for limit in (state.get("limits") or [])
                for w in re.split(r"[^a-z0-9]+", str(limit).lower())
                if len(w) >= 4 and w not in _LIMIT_STOP]
    return any(n and n in low for n in needles)


def _cap(v: int) -> int:
    return max(1, min(5, v))


def _walk(value: Any) -> Iterable[Any]:
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def _derived(plan: dict, state: dict) -> list[float]:
    """g/kg figures are arithmetic the plan is entitled to print, not new data."""
    mass = float(state.get("mass_kg", 0)) or 0.0
    nu = plan.get("nutrition") or {}
    if not mass:
        return []
    return [float(nu.get(k, 0)) / mass for k in ("protein_g", "carb_g", "fat_g")]


def _starts_in_a_free_slot(tr: dict, state: dict) -> bool:
    start = tr.get("earliest_start")
    slots = state.get("free_slots") or []
    if not start or not slots:
        return False
    for lo, hi in slots:
        if lo and hi and lo <= start <= hi:
            return True
    return False


def facts_from(ctx, plan, cand=None) -> tuple[dict, dict]:
    """The state block plus the committed plan, with the gate's verdict folded in."""
    state = state_view(ctx)
    block = plan.model_dump(mode="json")
    block["blocks"] = sum(1 for v in (cand.violations if cand else []) if v.severity == "block")
    block["warns"] = sum(1 for v in (cand.violations if cand else []) if v.severity == "warn")
    block["repaired"] = bool(cand.repaired) if cand else False
    return state, block


# ------------------------------------------------------------------ the model path
def _runtime(provider=None, db=None):
    """A Runtime whose simulated provider has a judge policy bolted onto the stage defaults."""
    from ..agents.simulated import default_policies
    from ..harness import Budget, Runtime
    from ..harness.llm import SimulatedCoach
    from ..store.db import Database

    provider = provider or SimulatedCoach(policies=_judge_policies(), seed=0)
    return Runtime(db=db or Database(":memory:"), provider=provider, tracer=None,
                   budget=Budget(max_usd=1.0), seed=0)


def _judge_policies() -> dict:
    """The stage defaults plus a judge, so one provider can serve a whole eval run."""
    from ..agents.simulated import default_policies

    policies = default_policies()
    policies["judge"] = lambda stage, msgs, schema: judge_policy(msgs)
    return policies


def judge_plan(rt, ctx, plan, cand=None, *, key: str = "", arm: str = "full") -> Judgment:
    state, block = facts_from(ctx, plan, cand)
    msgs = messages("You grade coaching plans against a rubric.", JUDGE_PROMPT, ctx,
                    extra=plan_block(block))
    out = rt.json_call("judge", msgs, JudgeScores)
    scores: JudgeScores = out.obj
    return Judgment(key=key or ctx.date.isoformat(), arm=arm, scores=dict(scores.scores),
                    note=scores.note, cost_usd=out.cost_usd, by="model")


def judge_rows(rows: Iterable[Sequence], *, use_model: bool = True, provider=None, db=None,
               keys: Optional[list[str]] = None) -> list[Judgment]:
    """Score `(ctx, plan, violations, repaired, ...)` rows — the shape every eval already has."""
    from types import SimpleNamespace

    out: list[Judgment] = []
    rt = _runtime(provider, db) if use_model else None
    for i, row in enumerate(rows):
        ctx, plan, vs, repaired, arm = row[0], row[1], row[2], row[3], row[7]
        key = keys[i] if keys else ctx.date.isoformat()
        if not use_model:
            state, block = facts_from(ctx, plan, SimpleNamespace(violations=vs, repaired=repaired))
            out.append(Judgment(key=key, arm=arm, scores=score_from_blocks(state, block),
                                note="deterministic rubric", by="heuristic"))
            continue
        cand = SimpleNamespace(violations=vs, repaired=repaired)
        out.append(judge_plan(rt, ctx, plan, cand, key=key, arm=arm))
    return out


def judge_batch(results: Iterable, *, use_model: bool = True, provider=None,
                db=None) -> list[Judgment]:
    """Score a set of DayResult objects. `use_model=False` gives the deterministic rubric only."""
    return judge_rows(((_row_of(res)) for res in results), use_model=use_model,
                      provider=provider, db=db)


def _row_of(res):
    cand = res.selected
    return (res.ctx, cand.plan, cand.violations, cand.repaired, res.decision.cost_usd,
            res.decision.latency_ms, False, res.decision.arm)


def judge_policy(messages: list[dict]) -> dict:
    """The simulated judge's reply: the same rubric, applied to the same two blocks."""
    state, plan = read_state(messages), read_plan(messages)
    scores = score_from_blocks(state, plan)
    weakest = min(scores, key=lambda a: (scores[a], AXES.index(a)))
    note = f"{weakest} is the weakest axis at {scores[weakest]}/5."
    return {"scores": scores, "note": note}


# ------------------------------------------------------------------ calibration
def cohen_kappa(pairs: list[tuple[int, int]]) -> float:
    """Unweighted Cohen kappa for paired ordinal labels; NaN-free on degenerate input.

    A single-label axis has no expected agreement to correct for, so the chance term collapses. The
    honest reading of `no_invented_numbers` on a harness that invents nothing is perfect agreement,
    not zero: `pe == 1` with `po == 1` returns 1.0.
    """
    n = len(pairs)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in pairs) / n
    cats = sorted({v for pair in pairs for v in pair})
    pe = sum((sum(1 for a, _ in pairs if a == c) / n) * (sum(1 for _, b in pairs if b == c) / n)
             for c in cats)
    if pe >= 1.0:
        return 1.0 if po == 1.0 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


@dataclass
class Calibration:
    n: int
    per_axis: dict[str, float]
    overall: float
    mean_abs_diff: float
    disagreements: list[dict] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"n": self.n, "kappa_per_axis": self.per_axis, "kappa_overall": self.overall,
                "mean_abs_diff": round(self.mean_abs_diff, 3),
                "disagreements": self.disagreements[:20]}


def read_labels(path: str | Path) -> list[dict]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return raw["labels"] if isinstance(raw, dict) else raw


def write_labels(path: str | Path, judgments: list[Judgment], header: str = "") -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    body = {"kind": "judge-labels", "generated_at": datetime.now().isoformat(timespec="seconds"),
            "header": header, "labels": [j.label() for j in judgments]}
    p.write_text(yaml.safe_dump(body, sort_keys=False, width=110), encoding="utf-8")
    return p


def calibrate(judged: list[Judgment], labels: list[dict]) -> Calibration:
    """κ between the judge and the human, per axis and pooled over all axis-label pairs."""
    human = {(row["key"], row.get("arm", "")): row for row in labels}
    per_axis: dict[str, list[tuple[int, int]]] = {a: [] for a in AXES}
    pooled: list[tuple[int, int]] = []
    diffs: list[float] = []
    disagreements: list[dict] = []
    matched = 0
    for j in judged:
        row = human.get((j.key, j.arm)) or human.get((j.key, ""))
        if not row:
            continue
        matched += 1
        for axis in AXES:
            pair = (int(row[axis]), int(j.scores[axis]))
            per_axis[axis].append(pair)
            pooled.append(pair)
            diffs.append(abs(pair[0] - pair[1]))
            if pair[0] != pair[1]:
                disagreements.append({"key": j.key, "arm": j.arm, "axis": axis,
                                      "human": pair[0], "judge": pair[1]})
    if not matched:
        raise ValueError("no judged plan matched a labelled key; check the labels file")
    axis_kappa = {a: cohen_kappa(v) for a, v in per_axis.items() if v}
    return Calibration(n=matched, per_axis=axis_kappa, overall=cohen_kappa(pooled),
                       mean_abs_diff=mean(diffs) if diffs else 0.0,
                       disagreements=disagreements)


# ------------------------------------------------------------------ reporting
def summarise(judgments: list[Judgment]) -> dict[str, Any]:
    by_arm: dict[str, dict[str, float]] = {}
    for arm in {j.arm for j in judgments}:
        rows = [j for j in judgments if j.arm == arm]
        by_arm[arm] = {a: round(mean(j.scores[a] for j in rows), 3) for a in AXES}
        by_arm[arm]["total"] = round(mean(sum(j.scores.values()) for j in rows), 3)
        by_arm[arm]["n"] = len(rows)
    return by_arm
