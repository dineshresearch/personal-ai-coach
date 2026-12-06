"""Run the 12-week simulation across arms, adherence policies and seeds, and write the tuning log.

A single-day eval answers "is this plan safe". Only the longitudinal loop answers "is a coach that
is safe every day also safe in week nine", and the answer depends on which knob you turn: the arm
(what the coach can see and cite), the adherence policy (what the athlete actually does), and the
seed (which athlete). This script runs the grid, stores every config, and prints the two contrasts
that matter — the arm effect at a fixed policy and the policy effect at a fixed arm — so the log
names the metric each knob moved instead of leaving a table to be read.

    python scripts/sweep.py                       # 3 arms x 4 policies x seed 7
    python scripts/sweep.py --seeds 7,11          # two athletes
    python scripts/sweep.py --arms full,rules_only --policies exact,overreach

Each run costs about a minute of CPU with the simulated provider, so the default grid is roughly
eight minutes; it writes each result the moment it finishes, so an interruption loses the runs still
pending, not the whole sweep.
"""
from __future__ import annotations

import argparse
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coach.agents.simulated import simulated_coach  # noqa: E402
from coach.eval.sim import COMPARE_COLUMNS, SimConfig, side_by_side, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

def _moves(base: dict, cand: dict, limit: int = 6) -> list[str]:
    """Metrics that changed, ordered by how much they changed relative to their own size.

    The columns carry different units, so a raw diff would rank a two-day change in rest days above
    a 0.2 shift in performance. Normalising by the base magnitude keeps the comparison honest, and a
    metric that was zero stays comparable because the denominator floors at 1.
    """
    rows = []
    for name, label, fmt in COMPARE_COLUMNS:
        a, b = base.get(name), cand.get(name)
        if a is None or b is None or a == b:
            continue
        rel = abs(b - a) / max(1.0, abs(a) if isinstance(a, (int, float)) else 1.0)
        rows.append((rel, f"{label}: {fmt.format(a)} -> {fmt.format(b)}"))
    rows.sort(key=lambda r: -r[0])
    return [text for _, text in rows[:limit]]


def _contrast(results: dict, base_key: str, cand_keys: list[str], heading: str) -> list[str]:
    lines = [f"\n### {heading}\n", f"reference: `{base_key}`\n"]
    base = results[base_key].outcomes
    for key in cand_keys:
        moves = _moves(base, results[key].outcomes)
        lines.append(f"- `{key}`")
        lines.extend([f"  - {m}" for m in moves] or ["  - no metric moved"])
    return lines


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weeks", type=int, default=12)
    ap.add_argument("--arms", default="full,no_retrieval,rules_only")
    ap.add_argument("--policies", default="exact,sloppy,overreach,undertrain")
    ap.add_argument("--seeds", default="7")
    ap.add_argument("--persona", default="master-endurance-38")
    ap.add_argument("--start", default="2026-03-01", help="last day of the exported history")
    ap.add_argument("--out", default="data/sweep", help="directory for the per-run yamls")
    ap.add_argument("--log", default="docs/tuning-log.md")
    args = ap.parse_args(argv)

    arms = [a for a in args.arms.split(",") if a]
    policies = [p for p in args.policies.split(",") if p]
    seeds = [int(s) for s in args.seeds.split(",") if s]
    out_dir = ROOT / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    # The config is written before the runs so a crashed sweep still leaves a reproducible command.
    (out_dir / "config.yaml").write_text(
        "kind: sweep-config\n"
        f"weeks: {args.weeks}\n"
        f"persona: {args.persona}\n"
        f"start: {args.start}\n"
        f"arms: [{', '.join(arms)}]\n"
        f"policies: [{', '.join(policies)}]\n"
        f"seeds: [{', '.join(str(s) for s in seeds)}]\n"
        f"provider: simulated\n"
        f"command: python scripts/sweep.py --weeks {args.weeks} --arms {args.arms} "
        f"--policies {args.policies} --seeds {args.seeds} --persona {args.persona} "
        f"--start {args.start}\n", encoding="utf-8")

    results = {}
    provider = simulated_coach(seed=0)      # same construction as `coach sim --provider sim`
    started = time.perf_counter()
    for seed in seeds:
        for arm in arms:
            for pol in policies:
                cfg = SimConfig(arm=arm, persona=args.persona, adherence=pol, weeks=args.weeks,
                                seed=seed, end=date.fromisoformat(args.start))
                res = simulate(cfg, provider=provider)
                results[cfg.key()] = res
                res.write(out_dir / f"{cfg.key().replace('/', '_')}.yaml")
                o = res.outcomes
                print(f"{cfg.key():34s} {res.elapsed_s:6.1f}s  perf {o['performance_gain']:+.3f} "
                      f"overreach {o['coach_overreach_days']:.0f} rest-weeks {o['weeks_with_rest']:.0f} "
                      f"risk {o['final_risk']:.2f} cost ${o['total_cost_usd']:.3f}", flush=True)
    total = time.perf_counter() - started

    table = side_by_side(results, order=list(results))
    ref_arm = f"full/exact/s{seeds[0]}"
    lines = [
        "# Tuning log — what each knob moved",
        "",
        f"Generated by `python scripts/sweep.py --weeks {args.weeks} --arms {args.arms} "
        f"--policies {args.policies} --seeds {args.seeds}` on {date.today().isoformat()} in "
        f"{total / 60:.1f} min with the simulated provider. Per-run records are in "
        f"`{'/'.join((args.out, 'config.yaml'))}` and the yamls beside it; the numbers below are "
        "read straight from those files, so any row can be re-derived.",
        "",
        "The three arms are the coach's *information* (full pipeline, no retrieval, deterministic "
        "rules only). The four policies are the *athlete* (does exactly what is planned, misses "
        "some sessions, adds intensity anyway, under-trains). Only the second dimension can show "
        "whether a safe daily plan survives an unsafe athlete.",
        "",
        table,
    ]
    for seed in seeds:
        same_policy = [f"{a}/exact/s{seed}" for a in arms if f"{a}/exact/s{seed}" in results]
        if len(same_policy) > 1:
            lines += _contrast(results, f"full/exact/s{seed}",
                               [k for k in same_policy if k != f"full/exact/s{seed}"],
                               f"Arm effect at exact adherence (seed {seed})")
        same_arm = [f"full/{p}/s{seed}" for p in policies if f"full/{p}/s{seed}" in results]
        if len(same_arm) > 1:
            lines += _contrast(results, f"full/exact/s{seed}",
                               [k for k in same_arm if k != f"full/exact/s{seed}"],
                               f"Adherence effect under the full arm (seed {seed})")

    log = ROOT / args.log
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nsweep of {len(results)} run(s) in {total / 60:.1f} min -> {log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
