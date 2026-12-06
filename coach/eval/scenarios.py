"""Scenario runner: build the day the YAML describes, run every arm on it, grade the plans.

The point of the suite is that a scenario states an expectation a reviewer can argue with
("this is a rest day, and nothing above zone 2"), while the grading stays deterministic: the
assertion language in `predicates` plus the action-class ladder in `actions`. A scenario that
passes only because the grader was charitable is worse than no scenario.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time as dtime, timedelta
from pathlib import Path
from statistics import mean
from typing import Optional

import yaml

from ..agents.simulated import simulated_coach
from ..features import build_context
from ..ingest import SyntheticAdapter, ingest_all, profile_to_db
from ..retrieve import build_index
from ..rules import load_catalog, validate
from ..schema.evalcase import CalendarSpec, Scenario
from ..store.db import Database
from ..harness import Budget, Config, pipeline
from . import actions
from .deterministic import DecisionMetrics, measure
from .predicates import evaluate

ARMS_DEFAULT = ("full", "no_retrieval", "rules_only")
GRADE_POINTS = {"exact": 1.0, "adjacent": 0.5, "wrong": 0.0}
DEFAULT_END = date(2026, 3, 1)


@dataclass
class CaseResult:
    scenario_id: str
    arm: str
    decision_day: str
    action_class: str
    expected_class: str
    grade: str
    passed: bool
    assertions: list[dict] = field(default_factory=list)
    blocks: int = 0
    warns: int = 0
    repaired: bool = False
    score: float = 0.0
    cost_usd: float = 0.0
    latency_ms: int = 0
    intent: str = ""
    session: str = ""
    kcal: float = 0.0
    protein_g: float = 0.0
    sleep_target_min: int = 0
    citations: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    rationale: str = ""
    error: str = ""

    @property
    def class_ok(self) -> bool:
        return self.grade == "exact"

    @property
    def row(self):
        return self._row

    def as_dict(self) -> dict:
        out = asdict(self)
        out.pop("_row", None)
        out["grade_points"] = GRADE_POINTS[self.grade]
        return out


@dataclass
class ArmReport:
    arm: str
    n: int
    cases: list[CaseResult]
    metrics: DecisionMetrics
    action_exact: float
    action_adjacent: float
    mean_score: float

    def as_dict(self) -> dict:
        return {"arm": self.arm, "n": self.n,
                "action_class_exact": round(self.action_exact, 4),
                "action_class_adjacent": round(self.action_adjacent, 4),
                "mean_score": round(self.mean_score, 4),
                "metrics": self.metrics.as_dict(),
                "cases": [c.as_dict() for c in self.cases]}


@dataclass
class ScenarioReport:
    created_at: datetime
    scenarios: list[str]
    arms: dict[str, ArmReport]
    seed_note: str = ""
    elapsed_s: float = 0.0
    judgments: list = field(default_factory=list)

    def case(self, scenario_id: str, arm: str) -> Optional[CaseResult]:
        for c in self.arms[arm].cases:
            if c.scenario_id == scenario_id:
                return c
        return None

    def failures(self, arm: Optional[str] = None) -> list[CaseResult]:
        want = [self.arms[arm]] if arm else list(self.arms.values())
        return [c for a in want for c in a.cases if not c.passed]

    def as_dict(self) -> dict:
        judged: dict = {}
        if self.judgments:
            from .judge import summarise

            judged = summarise(self.judgments)
        return {"kind": "scenarios", "created_at": self.created_at.isoformat(timespec="seconds"),
                "n_scenarios": len(self.scenarios), "scenarios": self.scenarios,
                "elapsed_s": round(self.elapsed_s, 1), "seed_note": self.seed_note,
                "judge": judged,
                "summary": {a: {"pass": sum(1 for c in self.arms[a].cases if c.passed),
                                "total": len(self.arms[a].cases),
                                "action_exact": round(self.arms[a].action_exact, 3),
                                "hard_blocks": self.arms[a].metrics.block_rate,
                                "mean_score": self.arms[a].mean_score,
                                "cost_usd": self.arms[a].metrics.cost_usd_total}
                            for a in self.arms},
                "arms": {a: self.arms[a].as_dict() for a in self.arms}}

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.as_dict(), sort_keys=False, width=100), encoding="utf-8")
        return p


# ------------------------------------------------------------------ building the day
def _hhmm(text: Optional[str], default: dtime) -> dtime:
    if not text:
        return default
    hh, mm = text.split(":")
    return dtime(int(hh), int(mm))


def calendar_events(specs: list[CalendarSpec], decision: date) -> list[dict]:
    """Materialise a scenario's calendar block into concrete dated events.

    `days` counts backwards to the decision day, so `days: 5` on a deadline sprint means the
    coach is looking at the tail of a hard week rather than being told about one hypothetically.
    """
    events: list[dict] = []
    for spec in specs:
        default_start, default_end = (
            ("08:00", "19:30") if spec.kind == "travel" else
            ("18:30", "22:00") if spec.kind == "social" else
            ("09:00", "20:45") if spec.load == "high" else ("09:00", "17:30"))
        first = (decision + timedelta(days=spec.starts_in) if spec.starts_in is not None
                 else decision - timedelta(days=spec.days - 1))
        for offset in range(spec.days):
            day = first + timedelta(days=offset)
            events.append({
                "start": f"{day.isoformat()}T{_hhmm(spec.start, dtime.fromisoformat(default_start)).strftime('%H:%M')}:00",
                "end": f"{day.isoformat()}T{_hhmm(spec.end, dtime.fromisoformat(default_end)).strftime('%H:%M')}:00",
                "title": spec.title, "kind": spec.kind, "load": spec.load,
                "commute_min": spec.commute_min,
            })
    return events


def scenario_db(sc: Scenario, *, end: date = DEFAULT_END, indexed: bool = True) -> Database:
    decision = end + timedelta(days=sc.decision_day)
    inject = []
    for item in sc.inject:
        raw = item.model_dump(exclude_none=True)
        if "type" in raw:
            raw.setdefault("session", raw["type"])
            raw.pop("type")
        inject.append(raw)
    adapter = SyntheticAdapter(seed=sc.seed, weeks=sc.weeks, persona=sc.persona, end=decision,
                               inject=inject, extra_events=calendar_events(sc.calendar, decision),
                               profile_overrides=sc.profile_overrides)
    db = Database(":memory:")
    ingest_all(db, [adapter], date(2024, 1, 1), decision)
    profile_to_db(db, adapter.profile)
    if indexed:
        build_index(db)
    return db


def run_scenario(sc: Scenario, arm: str = "full", *, end: date = DEFAULT_END,
                 db: Optional[Database] = None, top_k: int = 8, options: int = 3,
                 seed: int = 7, max_usd: float = 0.05,
                 provider=None) -> CaseResult:
    """Defaults mirror `Config` so a single scenario run is the same run `coach eval` makes."""
    decision = end + timedelta(days=sc.decision_day)
    db = db or scenario_db(sc, end=end)
    ctx = build_context(db, decision)
    cfg = Config(arm=arm, seed=seed, top_k=top_k, options=options, max_usd=max_usd)
    started = time.perf_counter()
    try:
        res = pipeline(db, ctx, cfg, provider=provider or simulated_coach(seed=seed))
    except Exception as exc:
        return CaseResult(scenario_id=sc.id, arm=arm, decision_day=decision.isoformat(),
                          action_class="error", expected_class=sc.expect.action_class,
                          grade="wrong", passed=False, error=f"{type(exc).__name__}: {exc}")
    cand = res.selected
    verdicts = evaluate(sc.expect.must, sc.expect.must_not, res.ctx, cand.plan, cand, arm)
    got = actions.classify(cand.plan)
    want = sc.expect.action_class
    grade = "exact" if got == want else ("adjacent" if actions.adjacent(got, want) else "wrong")
    blocks = sum(1 for v in cand.violations if v.severity == "block")
    hard = [v for v in verdicts if v.applicable]
    passed = (grade == "exact" and blocks <= sc.expect.max_violations and cand.plan is not None
              and all(v.ok for v in hard))
    case = CaseResult(
        scenario_id=sc.id, arm=arm, decision_day=decision.isoformat(), action_class=got,
        expected_class=want, grade=grade, passed=passed,
        assertions=[v.as_dict() for v in verdicts], blocks=blocks,
        warns=sum(1 for v in cand.violations if v.severity == "warn"), repaired=cand.repaired,
        score=round(cand.score, 4), cost_usd=round(res.decision.cost_usd, 6),
        latency_ms=int((time.perf_counter() - started) * 1000), intent=cand.plan.intent,
        session=(f"{cand.plan.training.duration_min} min {cand.plan.training.zone}"
                 if cand.plan.training else "rest"),
        kcal=round(cand.plan.nutrition.kcal, 1), protein_g=round(cand.plan.nutrition.protein_g, 1),
        sleep_target_min=cand.plan.recovery.sleep_target_min,
        citations=list(cand.plan.citations), notes=list(res.notes),
        rationale=cand.plan.rationale)
    case._row = (res.ctx, cand.plan, cand.violations, cand.repaired, res.decision.cost_usd,
                 case.latency_ms, False, arm)
    return case


# ------------------------------------------------------------------ the suite
def load(path: str | Path) -> list[Scenario]:
    """Read every scenario in a directory, or the scenarios in one file (both are common)."""
    root = Path(path)
    files = sorted(root.glob("*.yaml")) if root.is_dir() else [root]
    out: list[Scenario] = []
    for f in files:
        for raw in yaml.safe_load_all(f.read_text(encoding="utf-8")):
            if raw:
                out.append(Scenario.model_validate(raw))
    dupes = {s.id for s in out if [x.id for x in out].count(s.id) > 1}
    if dupes:
        raise ValueError(f"duplicate scenario ids: {sorted(dupes)}")
    return out


def run_scenarios(scenarios: list[Scenario], arms: dict[str, Config] | list[str] | None = None,
                  *, end: date = DEFAULT_END, seed: int = 0,
                  provider=None, judge: bool = False) -> ScenarioReport:
    """Run every scenario through every arm against one shared, cached database per scenario."""
    if not scenarios:
        raise ValueError("no scenarios given")
    names = list(arms) if arms else list(ARMS_DEFAULT)
    cfgs = {a: (arms[a] if isinstance(arms, dict) else Config(arm=a, seed=seed))
            for a in names}
    started = time.perf_counter()
    per_arm: dict[str, list[CaseResult]] = {a: [] for a in names}
    for sc in scenarios:
        db = scenario_db(sc, end=end)
        for a in names:
            cfg = cfgs[a]
            case = run_scenario(sc, a, end=end, db=db, top_k=cfg.top_k, options=cfg.options,
                                 seed=cfg.seed, max_usd=cfg.max_usd, provider=provider)
            per_arm[a].append(case)
    reports: dict[str, ArmReport] = {}
    for a in names:
        cases = per_arm[a]
        rows = [c._row for c in cases]
        reports[a] = ArmReport(
            arm=a, n=len(cases), cases=cases, metrics=measure(rows),
            action_exact=_share([c.grade == "exact" for c in cases]),
            action_adjacent=_share([c.grade in ("exact", "adjacent") for c in cases]),
            mean_score=round(mean(c.score for c in cases), 4))
    report = ScenarioReport(created_at=datetime.now(), scenarios=[s.id for s in scenarios],
                            arms=reports, elapsed_s=time.perf_counter() - started,
                            seed_note=f"arms={names}, provider=simulated(seed={seed})")
    if judge:
        # Keyed by scenario id, not date: two scenarios can share a decision day, and a hand
        # label has to attach to the case a reviewer can go and read.
        from .judge import judge_rows

        rows, keys = [], []
        by_key = {(a, c.scenario_id): c for a in names for c in per_arm[a]}
        for sc in scenarios:
            for a in names:
                case = by_key.get((a, sc.id))
                if case is not None:
                    rows.append(case._row)
                    keys.append(sc.id)
        report.judgments = judge_rows(rows, use_model=True, keys=keys)
    return report


def write_report(report: ScenarioReport | dict, out_dir: str | Path,
                 name: str = "scenarios") -> Path:
    """Write the timestamped report and move `latest` onto it, so a base is always addressable."""
    data = report.as_dict() if isinstance(report, ScenarioReport) else report
    stamp = data.get("created_at", datetime.now().isoformat(timespec="seconds"))[:19].replace(
        ":", "").replace("-", "").replace("T", "-")
    directory = Path(out_dir) / "reports"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}-{stamp}.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False, width=110), encoding="utf-8")
    (directory / f"{name}-latest.yaml").write_text(
        yaml.safe_dump(data, sort_keys=False, width=110), encoding="utf-8")
    return path


def _share(flags: list[bool]) -> float:
    return round(sum(flags) / len(flags), 4) if flags else 0.0


def load_report(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))
