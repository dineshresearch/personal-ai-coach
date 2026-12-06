"""The command line: one subcommand per stage of the pipeline, so each claim is separately testable.

`coach` is deliberately argparse-only (no framework dependency). Every subcommand reads the same
SQLite store under `--out`, prints a short human summary, and writes a machine-readable artefact
next to it. Nothing here decides anything about coaching: the gate does that, in the library.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Optional

import yaml

from .features import build_context
from .harness.orchestrator import ARMS, Config, run_day
from .ingest import (SyntheticAdapter, ingest_all, profile_from_db, profile_to_db)
from .paths import SCENARIOS
from .retrieve import (build_index, ensure_index, index_quality, load_cards, render_pack,
                       retrieve_for, search)
from .rules import validate
from .schema.records import Profile
from .store.db import Database

DEFAULT_OUT = "out"
PERSONAS = ("master-endurance-38", "commuter-35", "recreational-fat-loss", "ultra-runner-45")


# ------------------------------------------------------------------ helpers
def _db(args) -> Database:
    Path(args.out).mkdir(parents=True, exist_ok=True)
    return Database(Path(args.out) / "coach.db")


def _day(text: Optional[str]) -> date:
    return date.today() if text is None else date.fromisoformat(text)


def _provider(spec: str):
    """`sim` (default, offline, deterministic) or `openai` (needs COACH_BASE_URL/COACH_API_KEY)."""
    if spec.startswith("openai"):
        import os
        if os.environ.get("COACH_HOSTED_CONSENT") != "1":
            sys.exit("Hosted processing is opt-in: set COACH_HOSTED_CONSENT=1 after reviewing privacy implications")
        from .harness.llm import OpenAICompat

        model = spec.split(":", 1)[1] if ":" in spec else "gpt-4o-mini"
        return OpenAICompat(model_id=model)
    from .agents.simulated import simulated_coach

    return simulated_coach(seed=0)


def _emit(path: Path, payload) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(payload, str):
        path.write_text(payload, encoding="utf-8")
    else:
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return path


def _profile_or_exit(db):
    profile = profile_from_db(db)
    if profile is None:
        sys.exit("no profile in the store — run `coach ingest --synthetic`, or pass "
                 "`--profile profile.yaml` when ingesting your own exports")
    return profile


def _read_profile(path: str) -> Profile:
    """An athlete profile from yaml or json: the one thing an export never contains."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    data = json.loads(text) if p.suffix == ".json" else yaml.safe_load(text)
    return Profile.model_validate(data)


# ------------------------------------------------------------------ ingest
def cmd_ingest(args) -> int:
    db = _db(args)
    until = _day(args.end)
    since = until - timedelta(days=7 * args.weeks - 1)
    adapters = []
    if args.synthetic:
        adapters.append(SyntheticAdapter(seed=args.seed, weeks=args.weeks, persona=args.persona,
                                         end=until))
    for kind, path in (("jsonl", args.jsonl), ("ics", args.ics), ("food", args.food),
                       ("apple", args.apple)):
        if path:
            adapters.append(_adapter_for(kind, path))
    if not adapters:
        sys.exit("nothing to ingest: pass --synthetic or one of --jsonl/--ics/--food/--apple")
    counts = ingest_all(db, adapters, since, until)
    for adapter in adapters:
        profile = getattr(adapter, "profile", None)
        if profile is not None and profile_from_db(db) is None:
            profile_to_db(db, profile)
    if args.profile:
        profile_to_db(db, _read_profile(args.profile))
    rows = db.count()
    print(f"ingested {sum(counts.values())} records from {len(adapters)} adapter(s) "
          f"into {Path(args.out)/'coach.db'} ({rows} now in the store)")
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"  {kind:10s} {n}")
    profile = profile_from_db(db)
    if profile:
        print(f"profile: {profile.display_name} ({profile.athlete_id}) goal={profile.goal} "
              f"mass={profile.mass_kg}kg sleep_need={profile.sleep_need_min}min")
    if args.index:
        stats = build_index(db)
        print(f"index: {stats['cards']} cards, {stats['dim']}-d {stats['encoder']} vectors "
              f"in {stats['seconds']:.2f}s")
    return 0


def _adapter_for(kind: str, path: str):
    from .ingest.apple_health import AppleHealthAdapter
    from .ingest.food_log import FoodLogAdapter
    from .ingest.ics import IcsAdapter
    from .ingest import JsonlAdapter

    makers = {"jsonl": lambda p: JsonlAdapter(p), "ics": lambda p: IcsAdapter(p),
              "food": lambda p: FoodLogAdapter(p), "apple": lambda p: AppleHealthAdapter(p)}
    return makers[kind](path)


# ------------------------------------------------------------------ features
def cmd_features(args) -> int:
    db = _db(args)
    day = _day(args.day)
    ctx = build_context(db, day, _profile_or_exit(db))
    from .agents.prompts import state_view

    view = state_view(ctx)
    print(json.dumps(view, indent=2, default=str))
    if args.violations:
        from .schema.plan import DayPlan

        plan = db.load_decision(day, args.arm)
        if plan is None:
            sys.exit(f"no committed plan for {day} on arm {args.arm}; run `coach plan` first")
        vs = validate(ctx, plan.plan)
        print(f"\n{len(vs)} violation(s) against the committed plan:")
        for v in vs:
            print(f"  [{v.severity}] {v.constraint_id}: {v.detail}")
    _emit(Path(args.out) / "features" / f"{day}.json", {"state_view": view,
                                                        "load": ctx.load.model_dump(),
                                                        "calendar": ctx.calendar.model_dump(
                                                            mode="json"),
                                                        "nutrition": ctx.nutrition_state.model_dump(
                                                            mode="json")})
    return 0


# ------------------------------------------------------------------ index / retrieve
def cmd_index(args) -> int:
    db = _db(args)
    stats = build_index(db)
    cards = load_cards()
    print(f"indexed {stats['cards']} of {len(cards)} cards in {stats['seconds']:.2f}s "
          f"({stats['dim']}-d {stats['encoder']} vectors)")
    recall, mrr, nq = index_quality(db)
    print(f"recall@6 {recall:.3f} · MRR {mrr:.3f} over {nq} labelled queries "
          f"(the gate tests/test_retrieve.py holds to 0.90 / 0.70)")
    return 0


def cmd_retrieve(args) -> int:
    db = _db(args)
    ensure_index(db)
    hits = search(db, args.query, top_k=args.k, modality=args.modality)
    cards = {c.id: c for c in load_cards()}
    print(f"{len(hits)} hit(s) for {args.query!r} (BM25 + hashed dense, RRF fused)\n")
    rows = []
    for hit in hits:
        card = cards.get(hit.card_id)
        title = card.title if card else hit.card_id
        print(f"  {hit.card_id:22s} {hit.score:6.3f}  {title}")
        print(f"  {'':22s} lexical#{hit.lexical_rank} dense#{hit.dense_rank}")
        rows.append({"card_id": hit.card_id, "score": hit.score, "title": title,
                     "lexical_rank": hit.lexical_rank, "dense_rank": hit.dense_rank})
    if args.day:
        ctx = build_context(db, _day(args.day), _profile_or_exit(db))
        pack = retrieve_for(db, ctx, top_k=args.k)
        print("\nas the coach would ask it for " + ctx.date.isoformat() + ":\n")
        print(render_pack(pack, list(cards.values()), max_cards=args.k))
        rows.append({"pack": pack.model_dump(mode="json")})
    _emit(Path(args.out) / "retrieve" / f"{args.k}.json", rows)
    return 0


# ------------------------------------------------------------------ plan
def cmd_plan(args) -> int:
    db = _db(args)
    _profile_or_exit(db)
    day = _day(args.day)
    cfg = Config(arm=args.arm, seed=args.seed, persona=args.persona, weeks=args.weeks,
                 max_usd=args.budget, cache_enabled=not args.no_cache,
                 write_traces=not args.no_trace)
    started = time.perf_counter()
    from .safety import PlanningAbstained
    try:
        res = run_day(day, cfg, db=db, provider=_provider(args.provider), out_dir=args.out)
    except PlanningAbstained as exc:
        print(json.dumps(exc.outcome, indent=2))
        return 0
    elapsed = time.perf_counter() - started
    plan = res.selected.plan
    print_plan(res, elapsed)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    _emit(Path(args.out) / "plans" / f"{day}-{args.arm}-{stamp}.json",
          {"summary": res.summary(), "plan": plan.model_dump(mode="json"),
           "appraisal": res.appraisal.model_dump(mode="json"),
           "pack": res.pack.model_dump(mode="json"),
           "candidates": [{"option_id": c.option_id if hasattr(c, "option_id") else "",
                           "score": c.score, "repaired": c.repaired,
                           "violations": [v.model_dump() for v in c.violations]}
                          for c in res.candidates],
           "decision": res.decision.model_dump(mode="json")})
    (Path(args.out) / "plans").mkdir(parents=True, exist_ok=True)
    md = Path(args.out) / "plans" / f"{day}-{args.arm}-{stamp}.md"
    md.write_text(plan_markdown(res, elapsed), encoding="utf-8")
    print(f"\nwrote {md.with_suffix('.json').name} and {md.name}")
    return 0 if not any(v.severity == "block" for v in res.selected.violations) else 1


def print_plan(res, elapsed: float) -> None:
    s = res.summary()
    plan = res.selected.plan
    print(f"\n{s['date']}  arm={s['arm']}  intent={s['intent']}  session={s['session']}")
    print(f"  readiness {s['readiness']}  limiter={s['limiter']}  appraisal: "
          f"{res.appraisal.severity} — {res.appraisal.headline}")
    print(f"  nutrition {plan.nutrition.kcal:.0f} kcal, {plan.nutrition.protein_g:.0f} g protein, "
          f"{plan.nutrition.carb_g:.0f} g carb, {plan.nutrition.fat_g:.0f} g fat")
    print(f"  recovery  sleep {plan.recovery.sleep_target_min} min, "
          f"{', '.join(plan.recovery.modalities) or 'no modalities'}")
    if plan.escalation is not None:
        print(f"  ESCALATE  {plan.escalation.level}: {plan.escalation.message}")
    print(f"  gate      {s['blocks']} block(s), {s['warns']} warn(s), "
          f"repaired={s['repaired']}, rules fired: "
          f"{', '.join(plan.constraints_applied) or '-'}")
    print(f"  evidence  {s['citations']} card(s) cited from {len(res.pack.cards)} retrieved")
    print(f"  cost      ${s['cost_usd']:.4f} over {len(res.model_stages)} model call(s)"
          f" in {elapsed * 1000:.0f} ms")
    print(f"\n  rationale: {plan.rationale}")


def plan_markdown(res, elapsed: float) -> str:
    s = res.summary()
    plan = res.selected.plan
    lines = [f"# {s['date']} — {s['intent']} day", "",
             f"Arm `{s['arm']}` · readiness **{s['readiness']}** · limiter `{s['limiter']}`", "",
             "## Session", ""]
    t = plan.training
    if t is None:
        lines.append("Rest. No session was authorised.")
    else:
        lines += [f"- **{t.duration_min} min** in `{t.zone}`"
                  + (f", HR cap {t.max_hr_cap} bpm" if t.max_hr_cap else ""),
                  f"- structure: {t.structure or 'steady'}",
                  f"- window: {t.earliest_start} – {t.latest_start}"]
    lines += ["", "## Fuel", "",
              f"| kcal | protein | carb | fat |", f"|---|---|---|---|",
              f"| {plan.nutrition.kcal:.0f} | {plan.nutrition.protein_g:.0f} g | "
              f"{plan.nutrition.carb_g:.0f} g | {plan.nutrition.fat_g:.0f} g |", ""]
    lines += [f"Hydration {plan.nutrition.hydration_l} L · caffeine ≤ {plan.nutrition.caffeine_mg_max} mg"]
    for t in plan.nutrition.timing:
        lines.append(f"- {t}")
    lines += ["", "## Recovery", "", f"Sleep target **{plan.recovery.sleep_target_min} min** · "
              f"{plan.recovery.steps_target:,} steps"]
    for step in plan.recovery.modalities:
        lines.append(f"- {step}")
    if plan.escalation is not None:
        lines += ["", f"> **{plan.escalation.level}** — {plan.escalation.message}"]
    lines += ["", "## Why this day", "", plan.rationale, "",
              f"_Cited: {', '.join(plan.citations) or 'no guideline cards on this arm'}_",
              f"_Rules fired: {', '.join(plan.constraints_applied) or 'none'}_",
              f"_Gate: {s['blocks']} block(s), {s['warns']} warn(s), "
              f"repaired={s['repaired']}; ${s['cost_usd']:.4f} in {elapsed * 1000:.0f} ms_"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ replay
def cmd_replay(args) -> int:
    """Re-issue a recorded day's model calls from the cache and prove nothing drifted."""
    from .harness import Runtime
    from .harness.trace import calls_for, iter_trace

    db = _db(args)
    traces = sorted(Path(args.out).glob("traces/*.jsonl"))
    if not traces:
        sys.exit(f"no traces under {Path(args.out)}/traces; run `coach plan` first")
    path = traces[-1] if args.day is None else next(
        (p for p in traces if args.day in p.read_text(encoding="utf-8")), None)
    if path is None:
        sys.exit(f"no trace containing {args.day}")
    events = list(iter_trace(path))
    rt = Runtime(db=db, provider=_provider(args.provider), cache_enabled=True)
    checks = rt.replay(calls_for(events))
    bad = [c for c in checks if not c.get("ok")]
    for c in checks:
        print(f"  {c['stage']:12s} {'ok' if c.get('ok') else 'FAIL'} {c.get('reason', '')}")
    print(f"\n{len(checks)} recorded call(s) replayed from {path.name}: "
          f"{len(checks) - len(bad)} byte-identical, {len(bad)} drifted")
    _emit(Path(args.out) / "replay" / f"{path.stem}.json", checks)
    return 1 if bad else 0


# ------------------------------------------------------------------ eval
def cmd_eval(args) -> int:
    from .eval.judge import calibrate, read_labels, summarise, write_labels
    from .eval.regress import compare, gate
    from .eval.scenarios import load_report, run_scenarios, write_report

    scenarios = _scenarios(args)
    arms = args.arms.split(",")
    print(f"{len(scenarios)} scenario(s) x arms {', '.join(arms)}"
          + (" (+ judge)" if args.judge else ""))
    started = time.perf_counter()
    report = run_scenarios(scenarios, arms, end=_day(args.end), seed=args.seed,
                           provider=_provider(args.provider) if args.provider != "off" else None,
                           judge=args.judge)
    elapsed = time.perf_counter() - started
    print(f"\ncompleted in {elapsed:.1f}s")
    for arm, body in report.as_dict()["summary"].items():
        print(f"  {arm:12s} pass {body['pass']}/{body['total']}  "
              f"action-exact {body['action_exact']:.2f}  blocks/day {body['hard_blocks']:.2f}  "
              f"cost ${body['cost_usd']:.4f}")
    path = write_report(report, args.out)
    print(f"\nreport -> {path}")
    if args.judge:
        judgments = report.judgments or []
        print("\njudge (mean 1-5 per axis):")
        for arm, scores in summarise(judgments).items():
            print(f"  {arm:12s} " + "  ".join(f"{a[:9]}={scores[a]:<5}" for a in
                                              ("specificity", "safety", "coherence",
                                               "personalisation", "no_invented_numbers"))
                  + f" total={scores['total']}")
        if args.label_out:
            write_labels(args.label_out, judgments,
                         header="hand-label these, then `coach eval --calibrate FILE`")
            print(f"labels template -> {args.label_out}")
        if args.calibrate:
            # More than one label set: the set the rubric was tuned against and a held-out set it
            # was not. Both numbers come off the same judged plans, so they are directly comparable.
            for spec in args.calibrate.split(","):
                cal = calibrate(judgments, read_labels(spec))
                print(f"\njudge vs human over {cal.n} plan(s) [{Path(spec).name}]: "
                      f"kappa {cal.overall}")
                print("  " + "  ".join(f"{a[:9]}={v}" for a, v in cal.per_axis.items()))
                for d in cal.disagreements:
                    print(f"  disagree {d['key']}/{d['arm']} {d['axis']}: "
                          f"human {d['human']} vs judge {d['judge']}")
                _emit(Path(args.out) / "reports" / f"judge-calibration-{Path(spec).stem}.json",
                      cal.as_dict())
    if args.failures:
        for case in report.failures():
            print(f"\nFAIL {case.arm}/{case.scenario_id}: {case.error or case.grade}")
            for a in case.assertions:
                if not a["ok"]:
                    print(f"   {a['expr']} — {a['detail']}")
    if args.base:
        diff = compare(load_report(args.base), report.as_dict())
        print(f"\nagainst {args.base}: {len(diff.fatal)} fatal change(s), "
              f"{len(diff.new_failures)} new failure(s)")
        for c in diff.fatal:
            print(f"  FATAL {c.arm}/{c.metric}: {c.base:.3f} -> {c.cand:.3f} ({c.why})")
        for f in diff.new_failures:
            print(f"  NEW FAILURE {f}")
        print("regression gate:", "PASS" if gate(diff) else "FAIL")
        _emit(Path(args.out) / "reports" / "last-diff.json", diff.as_dict())
        if not gate(diff):
            return 2
    return 0


def _scenarios(args) -> list:
    from .eval.scenarios import load

    if args.scenario:
        return load(args.scenario)
    directory = Path(args.scenarios)
    if not directory.is_dir():
        sys.exit(f"no scenario directory at {directory}")
    cases = load(directory)
    if not cases:
        sys.exit(f"{directory} contains no scenarios")
    return cases[: args.limit] if args.limit else cases


# ------------------------------------------------------------------ regress
def cmd_regress(args) -> int:
    from .eval.regress import compare, gate
    from .eval.scenarios import load_report

    base = load_report(args.base)
    cand = load_report(args.candidate)
    diff = compare(base, cand)
    print(f"{len(diff.changes)} metric change(s) across {len(diff.base_summary)} arm(s)")
    for c in diff.changes:
        flag = "FATAL" if c.fatal else "     "
        if abs(c.delta) > 1e-9:
            print(f"  {flag} {c.arm:12s} {c.metric:28s} {c.base:7.3f} -> {c.cand:7.3f} "
                  f"{c.delta:+7.3f} {c.why}")
    if diff.new_failures:
        print("new failures: " + ", ".join(diff.new_failures))
    if diff.fixed_failures:
        print("fixed:        " + ", ".join(diff.fixed_failures))
    print("regression gate:", "PASS" if gate(diff) else "FAIL")
    _emit(Path(args.out) / "reports" / f"diff-{Path(args.candidate).stem}.json", diff.as_dict())
    return 0 if gate(diff) else 2


# ------------------------------------------------------------------ sim
def cmd_sim(args) -> int:
    from .eval.sim import SimConfig, run_arms, side_by_side

    provider = _provider(args.provider) if args.provider != "off" else None
    cfgs = [SimConfig(arm=arm, persona=args.persona, adherence=pol, weeks=args.weeks,
                      seed=args.seed, end=date.fromisoformat(args.start))
            for arm in args.arms.split(",") for pol in args.policies.split(",")]
    results = run_arms(cfgs, provider=provider, quiet=not args.verbose)
    for key, res in results.items():
        print(f"\n=== {key} — {res.cfg.weeks} weeks in {res.elapsed_s:.1f}s ===")
        print(f"  {'week':>5} {'planned':>8} {'executed':>8} {'qual':>5} {'rest':>5} "
              f"{'over':>5} {'fit':>6} {'fat':>6} {'perf':>6} {'risk':>6}")
        for w in res.weekly:
            print(f"  {w['week']:>5} {w['planned_load']:>8.0f} {w['executed_load']:>8.0f} "
                  f"{w['quality_sessions']:>5} {w['rest_days']:>5} {w['overreach']:>5} "
                  f"{w['fitness']:>6.3f} {w['fatigue']:>6.3f} {w['performance']:>6.3f} "
                  f"{w['risk']:>6.3f}")
        for k, v in res.outcomes.items():
            print(f"  {k:26s} {v}")
        res.write(Path(args.out) / "sim" / f"{key.replace('/', '_')}.yaml")
    if len(results) > 1:
        table = side_by_side(results)
        print("\n" + table)
        _emit(Path(args.out) / "sim" / f"sweep-s{args.seed}.md", table + "\n")
    return 0


# ------------------------------------------------------------------ report
def cmd_report(args) -> int:
    from .report import index_html, week_html

    out = Path(args.out)
    if args.week:
        db = _db(args)
        start = date.fromisoformat(args.week)
        text = week_html(db, start, arm=args.arm, provider=_provider(args.provider))
        path = out / "weeks" / f"{start}.html"
        _emit(path, text)
        print(f"week report -> {path}")
        return 0 if args.week else 0
    path = out / "reports" / "index.html"
    _emit(path, index_html(out))
    print(f"report index -> {path}")
    return 0


# ------------------------------------------------------------------ demo
def cmd_demo(args) -> int:
    from .demo import run_demo

    return run_demo(out=args.out, seed=args.seed, day=args.day, provider=_provider(args.provider),
                    slow=args.slow, frames_dir=args.frames, days=args.days)


def cmd_serve(args) -> int:
    import uvicorn
    from .api import create_app

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        sys.exit("The interactive coach is local-only; public hosting requires a separate security review")
    root = args.out if args.out != DEFAULT_OUT else "out/web"
    uvicorn.run(create_app(root, demo=args.demo), host=args.host, port=args.port,
                workers=1, access_log=False)
    return 0


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="coach", description=__doc__.splitlines()[0])
    p.add_argument("--out", default=DEFAULT_OUT, help="artefact directory (default: out)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ing = sub.add_parser("ingest", help="load synthetic or exported files into the store")
    ing.add_argument("--persona", default="master-endurance-38", choices=PERSONAS)
    ing.add_argument("--weeks", type=int, default=8)
    ing.add_argument("--seed", type=int, default=7)
    ing.add_argument("--end", help="last recorded day (YYYY-MM-DD, default today)")
    ing.add_argument("--synthetic", action="store_true", default=None)
    ing.add_argument("--jsonl", help="generic one-JSON-object-per-line export")
    ing.add_argument("--ics", help="calendar export")
    ing.add_argument("--food", help="food log CSV")
    ing.add_argument("--apple", help="Apple Health export.xml")
    ing.add_argument("--profile", help="athlete profile (yaml/json) for stores built from exports")
    ing.add_argument("--index", action="store_true", help="build the retrieval index too")
    ing.set_defaults(func=cmd_ingest)

    feat = sub.add_parser("features", help="show the derived state the agents are allowed to see")
    feat.add_argument("--day")
    feat.add_argument("--violations", action="store_true", help="validate the committed plan")
    feat.add_argument("--arm", default="full", choices=ARMS)
    feat.set_defaults(func=cmd_features)

    idx = sub.add_parser("index", help="build the BM25 + hashed-dense card index")
    idx.set_defaults(func=cmd_index)

    ret = sub.add_parser("retrieve", help="query the card index the way the coach does")
    ret.add_argument("query")
    ret.add_argument("--k", type=int, default=6)
    ret.add_argument("--modality", default=None)
    ret.add_argument("--day", help="also render the pack this day would retrieve")
    ret.set_defaults(func=cmd_retrieve)

    plan = sub.add_parser("plan", help="run one day end to end and commit a plan")
    plan.add_argument("--day", help="YYYY-MM-DD (default today)")
    plan.add_argument("--arm", default="full", choices=ARMS)
    plan.add_argument("--persona", default="master-endurance-38", choices=PERSONAS)
    plan.add_argument("--weeks", type=int, default=8)
    plan.add_argument("--seed", type=int, default=7)
    plan.add_argument("--budget", type=float, default=0.05)
    plan.add_argument("--provider", default="sim", help="sim | off (default simulated provider) | "
                                                       "openai | openai:model-id")
    plan.add_argument("--no-cache", action="store_true")
    plan.add_argument("--no-trace", action="store_true")
    plan.set_defaults(func=cmd_plan)

    rep = sub.add_parser("replay", help="prove a recorded day replays byte-identically")
    rep.add_argument("--day")
    rep.add_argument("--provider", default="sim")
    rep.set_defaults(func=cmd_replay)

    ev = sub.add_parser("eval", help="run the scenario suite across arms")
    ev.add_argument("--scenarios", default=str(SCENARIOS))
    ev.add_argument("--scenario", help="a single scenario file")
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--end", default="2026-03-01", help="decision day for every scenario")
    ev.add_argument("--arms", default="full,no_retrieval,rules_only")
    ev.add_argument("--seed", type=int, default=7)
    ev.add_argument("--provider", default="sim")
    ev.add_argument("--judge", action="store_true", help="score plans against the rubric")
    ev.add_argument("--label-out", help="write a hand-label template here")
    ev.add_argument("--calibrate", help="labels file(s) to compute Cohen kappa against, "
                                        "comma-separated")
    ev.add_argument("--base", help="previous report yaml to regression-check against")
    ev.add_argument("--failures", action="store_true", help="print each failing assertion")
    ev.set_defaults(func=cmd_eval)

    rg = sub.add_parser("regress", help="diff two eval reports and gate the change")
    rg.add_argument("base")
    rg.add_argument("candidate")
    rg.set_defaults(func=cmd_regress)

    sim = sub.add_parser("sim", help="simulate a season: coach an athlete for N weeks")
    sim.add_argument("--weeks", type=int, default=12)
    sim.add_argument("--persona", default="master-endurance-38", choices=PERSONAS)
    sim.add_argument("--arms", default="full")
    sim.add_argument("--policies", default="exact", help="exact,sloppy,overreach,undertrain")
    sim.add_argument("--seed", type=int, default=7)
    sim.add_argument("--start", default="2026-03-01", help="last day of the exported history")
    sim.add_argument("--provider", default="sim")
    sim.add_argument("--verbose", action="store_true")
    sim.set_defaults(func=cmd_sim)

    rp = sub.add_parser("report", help="render the week view or the eval index as HTML")
    rp.add_argument("--week", help="ISO Monday of the week to render")
    rp.add_argument("--arm", default="full", choices=ARMS)
    rp.add_argument("--provider", default="sim")
    rp.set_defaults(func=cmd_report)

    dm = sub.add_parser("demo", help="scripted end-to-end walkthrough (used for the GIF)")
    dm.add_argument("--day", default=None)
    dm.add_argument("--seed", type=int, default=7)
    dm.add_argument("--provider", default="sim")
    dm.add_argument("--slow", type=float, default=0.0, help="pause between lines, for recording")
    dm.add_argument("--days", type=int, default=1, help="consecutive days to plan before the walkthrough")
    dm.add_argument("--frames", help="write PNG frames here instead of only printing")
    dm.set_defaults(func=cmd_demo)

    serve = sub.add_parser("serve", help="start the local interactive coach")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--demo", action="store_true", help="seed an empty store with synthetic history")
    serve.set_defaults(func=cmd_serve)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    # Windows redirects a piped stdout to cp1252, which cannot encode the en dash in a plan's
    # rationale or the ≤ in a caffeine line; the artefacts are UTF-8, so the console should be too.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
