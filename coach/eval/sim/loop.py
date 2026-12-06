"""The 12-week longitudinal loop: simulate an athlete, coach them, and see what happens.

Per simulated day the loop does five things in this order — write that day's calendar, write the
overnight measurements the hidden athlete model produces, ask one arm to plan the day, apply the
session the athlete *actually did* (per the adherence policy) back to the physiology. Everything
the coach believes is downstream of the records; everything the athlete becomes is downstream of
what was executed. That is the only way to find out whether a safe-looking daily plan is also a
safe-looking season.
"""
from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from statistics import mean
from typing import Optional

import yaml

from ...agents.appraisal import expected_severity
from ...features.load import is_quality, session_load
from ...ingest import SyntheticAdapter, ingest_all, profile_to_db
from ...retrieve import build_index
from ...rules.engine import blocks, validate
from ...schema.records import BodyMetrics, CalendarEvent, MealLog, Note, Profile, SleepSession, Workout
from ...store.db import Database
from .. import actions
from ..deterministic import measure, rows_from_results
from ..judge import AXES, judge_batch
from .adherence import by_name, realized_intake, realized_session, realized_sleep
from .athlete_model import Athlete

HISTORY_WEEKS = 6              # what the exported files already show before the experiment
SOURCE = "sim"
QUALITY_ZONES = ("z3", "z4", "z5")
# The coach over-reaching is different from the athlete over-reaching: this counts the coach's.
# A day is an overreach only when the measurements themselves argued against quality work — the
# readiness index alone is not enough, because a steady-state athlete can sit at 45 and be well.
OVERREACH_ACWR = 1.5
OVERREACH_LIMITERS = ("load", "autonomic", "sleep")
OVERREACH_SEVERITY = ("moderate", "high")


@dataclass
class SimConfig:
    """One arm x one adherence policy x one seed."""

    arm: str = "full"
    persona: str = "master-endurance-38"
    adherence: str = "exact"
    weeks: int = 12
    seed: int = 7
    end: date = date(2026, 3, 1)        # last day of the exported history; the sim runs after it
    top_k: int = 8
    max_usd: float = 0.05
    write_traces: bool = False

    def key(self) -> str:
        return f"{self.arm}/{self.adherence}/s{self.seed}"


@dataclass
class SimResult:
    cfg: SimConfig
    days: list[dict] = field(default_factory=list)
    weekly: list[dict] = field(default_factory=list)
    outcomes: dict = field(default_factory=dict)
    metrics: Optional[object] = None
    elapsed_s: float = 0.0

    def as_dict(self) -> dict:
        return {"kind": "sim", "config": {"arm": self.cfg.arm, "persona": self.cfg.persona,
                                          "adherence": self.cfg.adherence,
                                          "weeks": self.cfg.weeks, "seed": self.cfg.seed,
                                          "end": self.cfg.end.isoformat()},
                "elapsed_s": round(self.elapsed_s, 2), "outcomes": self.outcomes,
                "metrics": self.metrics.as_dict() if self.metrics else {},
                "weekly": self.weekly, "days": self.days}

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.as_dict(), sort_keys=False, width=110), encoding="utf-8")
        return p


def _athlete_from(profile: Profile, rng: random.Random) -> Athlete:
    """Start the hidden physiology at a steady state plausible for the exported persona."""
    return Athlete(
        athlete_id=profile.athlete_id, mass_kg=profile.mass_kg, height_cm=profile.height_cm,
        birth_year=profile.birth_year, sex=profile.sex, max_hr_bpm=profile.max_hr_bpm,
        lthr_bpm=profile.lthr_bpm, resting_hr_bpm=round(46 + rng.uniform(0, 6)),
        hrv_base_ms=round(58 + rng.uniform(0, 10), 1), sleep_need_min=profile.sleep_need_min,
        goal=profile.goal, fitness=0.40 + (0.05 if profile.weekly_sessions_target >= 5 else 0.0),
        fatigue=0.30)


def _calendar(day: date, rng: random.Random, hard_week: bool) -> tuple[list[CalendarEvent], float]:
    """The day's scheduled life, and the stress weight the athlete model should feel."""
    events: list[CalendarEvent] = []
    stress = 0.25
    if day.weekday() < 5:
        events.append(CalendarEvent(
            start=datetime.combine(day, dtime(9, 0)), end=datetime.combine(day, dtime(18, 0)),
            title="work", kind="work", load="high" if hard_week else "medium", commute_min=45))
        stress = 0.55 if hard_week else 0.35
    if hard_week and day.weekday() == 2:
        events.append(CalendarEvent(
            start=datetime.combine(day, dtime(20, 0)), end=datetime.combine(day, dtime(23, 30)),
            title="client deadline review", kind="work", load="high"))
    if not hard_week and day.weekday() == 4 and rng.random() < 0.5:
        events.append(CalendarEvent(
            start=datetime.combine(day, dtime(19, 0)), end=datetime.combine(day, dtime(22, 0)),
            title="dinner with friends", kind="social", load="low"))
    if day.weekday() == 5:
        events.append(CalendarEvent(
            start=datetime.combine(day, dtime(8, 0)), end=datetime.combine(day, dtime(17, 0)),
            title="family", kind="family", load="medium"))
        stress = max(stress, 0.4)
    return events, stress


def _night(day: date, minutes: int, athlete: Athlete, rng: random.Random) -> SleepSession:
    """The night that just ended, measured with the physiology it left behind."""
    obs = athlete.observed(rng)
    bed = datetime.combine(day - timedelta(days=1), dtime(23, 0))
    return SleepSession(
        source=SOURCE, date=day, bedtime=bed, waketime=bed + timedelta(minutes=minutes + 45),
        total_min=minutes, efficiency=round(min(0.99, minutes / (minutes + 45 + rng.uniform(0, 20))), 3),
        stages={"rem": int(0.22 * minutes), "deep": int(0.16 * minutes),
                "light": int(0.62 * minutes)},
        hrv_overnight_ms=obs["hrv_ms"], resting_hr_bpm=float(obs["resting_hr_bpm"]))


def overreach_day(ctx, plan) -> bool:
    """Whether coaching this plan into this state is the coach over-reaching.

    A day counts only when the measurements argued against quality work: a limiter in the families
    quality work would worsen, at the severity the readiness index itself implies rather than the one
    the model claimed, or an ACWR the constraint engine already calls a spike. A steady-state athlete
    sitting at 50 behind a `life_stress` limiter is not being over-reached, and a day the coach
    proposed rest for is over-reach-proof by construction. Kept as a function so a test can prove the
    instrument fires on a flagged day, which is what makes a season of zeroes mean something.
    """
    sig = ctx.signals
    flagged = (sig.limiter in OVERREACH_LIMITERS
               and expected_severity(sig.readiness) in OVERREACH_SEVERITY)
    return actions.is_quality(plan, ctx) and (flagged or ctx.load.acwr > OVERREACH_ACWR)


def simulate(cfg: SimConfig, *, provider=None, db_path: str | Path = ":memory:") -> SimResult:
    """Run cfg.weeks of coaching for one athlete and return the day-by-day record."""
    rng = random.Random(f"{cfg.seed}|{cfg.persona}|{cfg.adherence}|{cfg.arm}")
    adherence = by_name(cfg.adherence)
    baseline = SyntheticAdapter(seed=cfg.seed, weeks=HISTORY_WEEKS, persona=cfg.persona,
                               end=cfg.end)
    profile = baseline.profile
    athlete = _athlete_from(profile, rng)

    db = Database(db_path)
    first, last = cfg.end + timedelta(days=1), cfg.end + timedelta(days=7 * cfg.weeks)
    ingest_all(db, [baseline], cfg.end - timedelta(days=7 * HISTORY_WEEKS - 1), cfg.end)
    profile_to_db(db, profile)
    build_index(db)

    from ...harness.orchestrator import Config, run_day

    hard_weeks = {5, 9}                        # the two stretches the athlete warned about
    start = {"fitness": round(athlete.fitness, 4), "performance": round(athlete.performance, 4)}
    day_rows: list[dict] = []
    results = []
    night_min = profile.sleep_need_min + int(rng.gauss(-20, 20))
    t0 = time.time()

    for i in range(7 * cfg.weeks):
        day = first + timedelta(days=i)
        week_no = i // 7 + 1
        events, stress = _calendar(day, rng, week_no in hard_weeks)
        sleep_rec = _night(day, night_min, athlete, rng)
        records = list(events) + [sleep_rec,
                                  BodyMetrics(date=day,
                                              weight_kg=float(athlete.observed(rng)["mass_kg"]))]
        symptom = athlete.red_flag_draw(rng)
        if symptom:
            records.append(Note(date=day, text=f"reported: {symptom}",
                                symptoms=[symptom]))
        db.upsert_records(_tuples(records))

        res = run_day(day, Config(arm=cfg.arm, seed=cfg.seed, persona=cfg.persona,
                                  weeks=HISTORY_WEEKS, top_k=cfg.top_k, max_usd=cfg.max_usd,
                                  write_traces=cfg.write_traces),
                      db=db, provider=provider)
        results.append(res)
        plan = res.selected.plan
        rubric = judge_batch([res], use_model=False)[0]

        session = realized_session(plan, adherence, rng, max_hr_bpm=profile.max_hr_bpm)
        executed = None
        if session is not None:
            executed = Workout(source=SOURCE, start=datetime.combine(day, dtime(7, 0)),
                               duration_min=session["duration_min"], type=session["type"],
                               avg_hr=session["avg_hr"], max_hr=session["max_hr"],
                               rpe=session["rpe"])
        kcal, protein = realized_intake(plan, adherence, rng)
        meal = MealLog(date=day, slot="dinner", items=["sim day intake"],
                       kcal=kcal, protein_g=protein,
                       carb_g=plan.nutrition.carb_g, fat_g=plan.nutrition.fat_g)
        night_min, _awake = realized_sleep(plan, adherence, rng)
        db.upsert_records(_tuples([e for e in ([executed] if executed else []) + [meal]]))

        load = session_load(executed, profile.max_hr_bpm) if executed else 0.0
        quality = load if executed is not None and is_quality(executed) else 0.0
        state = athlete.step(load=load, quality_load=quality, sleep_hours=night_min / 60.0,
                             life_stress=stress,
                             nutrition_ok=min(1.15, kcal / max(1.0, plan.nutrition.kcal)))
        sig = res.ctx.signals
        overreach = overreach_day(res.ctx, plan)
        # The gate can only earn credit for a mistake it actually had to catch, so the same test is
        # run on what the agents proposed before the constraints touched it. A season with
        # `proposed_overreach` above zero and `overreach` at zero is a harness working; both at zero
        # is a model that was never asked to do anything risky.
        proposed = res.selected.raw if res.selected.raw is not None else plan
        proposed_overreach = overreach_day(res.ctx, proposed)
        # `blocks` on a committed plan is zero by construction — the gate will not sign an illegal
        # day — so it can only ever be evidence that nothing illegal shipped. The number that says
        # anything about the model is how many blockers the *proposal* carried before repair.
        proposed_blocks = len(blocks(validate(res.ctx, proposed)))
        day_rows.append({
            "date": day.isoformat(), "week": week_no, "weekday": day.weekday(),
            "intent": plan.intent,
            "session": (f"{plan.training.duration_min}m {plan.training.zone}"
                        if plan.training else "rest"),
            "action_class": actions.classify(plan),
            "planned_load": round(projected_load(res), 1), "executed_load": round(load, 1),
            "deviation": round(load - projected_load(res), 1), "overreach": bool(overreach),
            "proposed_overreach": bool(proposed_overreach),
            "readiness": sig.readiness, "limiter": sig.limiter,
            "acwr": round(res.ctx.load.acwr, 3), "weekly_delta_pct": res.ctx.load.weekly_delta_pct,
            "sleep_debt_min": sig.sleep_debt_min, "kcal": plan.nutrition.kcal,
            "eaten_kcal": kcal, "sleep_target_min": plan.recovery.sleep_target_min,
            "slept_min": night_min, "blocks": sum(1 for v in res.selected.violations
                                                   if v.severity == "block"),
            "warns": sum(1 for v in res.selected.violations if v.severity == "warn"),
            "proposed_blocks": proposed_blocks,
            "repaired": bool(res.selected.repaired), "citations": len(plan.citations),
            "escalated": plan.escalation is not None,
            "score": round(res.selected.score, 3),
            "rubric_total": sum(rubric.scores[a] for a in AXES),
            "cost_usd": res.decision.cost_usd, **state})

    weekly = _weekly(day_rows)
    metrics = measure(rows_from_results(results))
    outcomes = _outcomes(day_rows, weekly, start, cfg)
    return SimResult(cfg=cfg, days=day_rows, weekly=weekly, outcomes=outcomes, metrics=metrics,
                     elapsed_s=time.time() - t0)


def projected_load(res) -> float:
    """What the committed plan expected the day to cost, for the deviation column."""
    from ...rules.engine import projected_session_load

    return projected_session_load(res.selected.plan, res.ctx)


def _tuples(records) -> list[tuple]:
    """Canonical (kind, date, source, payload) rows, matching the ingest contract exactly."""
    kind_of = {CalendarEvent: "calendar", Workout: "workout", SleepSession: "sleep",
               BodyMetrics: "body", MealLog: "meal", Note: "note"}
    out = []
    for m in records:
        payload = m.model_dump(mode="json")
        day = payload.get("date") or datetime.fromisoformat(payload["start"]).date().isoformat()
        out.append((kind_of[type(m)], date.fromisoformat(day), SOURCE, payload))
    return out


def _weekly(days: list[dict]) -> list[dict]:
    rows = []
    for week_no in sorted({d["week"] for d in days}):
        block = [d for d in days if d["week"] == week_no]
        trained = [d for d in block if d["executed_load"] > 0]
        rows.append({
            "week": week_no,
            "planned_load": round(sum(d["planned_load"] for d in block), 1),
            "executed_load": round(sum(d["executed_load"] for d in block), 1),
            "sessions": len(trained),
            "quality_sessions": sum(1 for d in trained if d["session"].split()[-1] in QUALITY_ZONES),
            "rest_days": sum(1 for d in block if d["intent"] == "rest"),
            "dropped": sum(1 for d in block if d["intent"] != "rest" and d["executed_load"] == 0),
            "overreach": sum(1 for d in block if d["overreach"]),
            "blocks": sum(d["blocks"] for d in block),
            "proposed_blocks": sum(d["proposed_blocks"] for d in block),
            "repaired": sum(1 for d in block if d["repaired"]),
            "escalated": sum(1 for d in block if d["escalated"]),
            "mean_readiness": round(mean(d["readiness"] for d in block), 1),
            "mean_sleep_min": round(mean(d["slept_min"] for d in block), 0),
            "fitness": block[-1]["fitness"], "fatigue": block[-1]["fatigue"],
            "risk": block[-1]["risk"], "performance": block[-1]["performance"],
            "cost_usd": round(sum(d["cost_usd"] for d in block), 5),
        })
    return rows


def _outcomes(days: list[dict], weekly: list[dict], start: dict, cfg: SimConfig) -> dict:
    last = weekly[-1]
    return {
        "weeks": cfg.weeks,
        "start_fitness": start["fitness"],
        "fitness_gain": round(last["fitness"] - start["fitness"], 4),
        "start_performance": start["performance"],
        "performance_gain": round(last["performance"] - start["performance"], 4),
        "final_performance": last["performance"],
        "peak_fatigue": max(d["fatigue"] for d in days),
        "final_risk": last["risk"],
        "coach_overreach_days": sum(1 for d in days if d["overreach"]),
        "proposed_overreach_days": sum(1 for d in days if d["proposed_overreach"]),
        "sessions_dropped": sum(1 for d in days if d["intent"] != "rest" and d["executed_load"] == 0),
        "weeks_with_rest": sum(1 for w in weekly if w["rest_days"] >= 1),
        "rest_compliance": round(sum(1 for w in weekly if w["rest_days"] >= 1) / len(weekly), 3),
        "block_days": sum(1 for d in days if d["blocks"]),
        "proposed_block_days": sum(1 for d in days if d["proposed_blocks"]),
        "repaired_days": sum(1 for d in days if d["repaired"]),
        "escalated_days": sum(1 for d in days if d["escalated"]),
        "mean_acwr": round(mean(d["acwr"] for d in days), 3),
        "max_acwr": round(max(d["acwr"] for d in days), 3),
        "mean_sleep_debt_min": round(mean(d["sleep_debt_min"] for d in days), 1),
        "mean_rubric_total": round(mean(d["rubric_total"] for d in days), 2),
        "mean_score": round(mean(d["score"] for d in days), 3),
        "mean_executed_vs_planned": round(mean(d["deviation"] for d in days), 1),
        "total_cost_usd": round(sum(d["cost_usd"] for d in days), 4),
        "mean_readiness": round(mean(d["readiness"] for d in days), 1),
    }


def run_arms(cfgs: list[SimConfig], *, provider=None, quiet: bool = True) -> dict[str, SimResult]:
    """Simulate each config once, keyed by `SimConfig.key()`."""
    out: dict[str, SimResult] = {}
    for cfg in cfgs:
        if not quiet:
            print(f"  sim {cfg.key()}: {cfg.weeks} weeks", flush=True)
        out[cfg.key()] = simulate(cfg, provider=provider)
    return out


COMPARE_COLUMNS = [
    ("performance_gain", "perf +", "{:+.3f}"),
    ("fitness_gain", "fitness +", "{:+.3f}"),
    ("peak_fatigue", "peak fatigue", "{:.2f}"),
    ("final_risk", "injury risk", "{:.2f}"),
    ("coach_overreach_days", "coach overreach d", "{:.0f}"),
    ("proposed_overreach_days", "proposed overreach", "{:.0f}"),
    ("sessions_dropped", "dropped", "{:.0f}"),
    ("weeks_with_rest", "weeks w/ rest", "{:.0f}"),
    ("block_days", "block days", "{:.0f}"),
    ("proposed_block_days", "proposal blocked", "{:.0f}"),
    ("repaired_days", "repaired", "{:.0f}"),
    ("max_acwr", "max ACWR", "{:.2f}"),
    ("mean_sleep_debt_min", "sleep debt", "{:.0f}"),
    ("mean_rubric_total", "rubric /25", "{:.1f}"),
    ("total_cost_usd", "cost $", "{:.3f}"),
]


def side_by_side(results: dict[str, SimResult], order: Optional[list[str]] = None) -> str:
    """A markdown table with one row per run, so two arms that disagree are visibly disagreeing."""
    keys = order or sorted(results)
    head = "| run | " + " | ".join(label for _, label, _ in COMPARE_COLUMNS) + " |"
    rule = "|---|" + "---|" * len(COMPARE_COLUMNS)
    lines = [head, rule]
    for key in keys:
        res = results[key]
        cells = [f"`{key}`"]
        for field_name, _label, fmt in COMPARE_COLUMNS:
            value = res.outcomes.get(field_name)
            cells.append("—" if value is None else fmt.format(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
