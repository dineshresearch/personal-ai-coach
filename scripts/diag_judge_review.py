"""Print the judge's evidence for every scenario/arm pair, for hand-authoring `data/judge/labels.yaml`.

Read-only diagnostic: it re-runs the scenario cases and shows what each rubric anchor actually saw
(the committed note, the fuel figures, and the stray numbers the traceability check rejected).
Labels written from this output are the human half of the kappa calculation; the judge itself is
not consulted for them, so a reviewer can disagree with the arithmetic.

    python scripts/diag_judge_review.py [--arm full] [scenario_id ...]
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from coach.eval.judge import (_derived, _walk, coherence_flags, facts_from,  # noqa: E402
                              score_from_blocks)
from coach.eval.predicates import _is_traceable, _numbers  # noqa: E402
from coach.eval.scenarios import ARMS_DEFAULT, DEFAULT_END, load, run_scenarios  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def evidence(state: dict, block: dict) -> dict:
    prose = str(block.get("rationale", ""))
    trace = [float(v) for v in _walk(state) if isinstance(v, (int, float))]
    trace += [float(v) for v in _walk(block) if isinstance(v, (int, float))]
    trace += _derived(block, state)
    tr = block.get("training") or {}
    nu = block.get("nutrition") or {}
    rc = block.get("recovery") or {}
    mass = float(state.get("mass_kg", 70)) or 70.0
    return {
        "stray": [n for n in _numbers(prose) if not _is_traceable(n, trace)],
        "dur": tr.get("duration_min"), "zone": tr.get("zone"), "type": tr.get("type"),
        "struct": bool(tr.get("structure")), "start": tr.get("earliest_start"),
        "kcal": nu.get("kcal"), "prot": round(float(nu.get("protein_g", 0)) / mass, 2),
        "carbs": round(float(nu.get("carb_g", 0)) / mass, 2),
        "sleep": rc.get("sleep_target_min"), "mods": len(rc.get("modalities") or []),
        "esc": (block.get("escalation") or {}).get("level"),
        "cites": len(block.get("citations") or []),
        "note": prose,
    }


def main(argv: list[str]) -> int:
    arms, only = list(ARMS_DEFAULT), []
    if argv[:1] == ["--arm"]:
        arms, argv = [argv[1]], argv[2:]
    needle = [a for a in argv if not a.startswith("-")]
    scenarios = [sc for sc in load(ROOT / "data" / "scenarios")
                 if not needle or any(n in sc.id for n in needle)]
    report = run_scenarios(scenarios, arms=arms, end=DEFAULT_END)
    for arm in arms:
        for case in report.arms[arm].cases:
            ctx, plan, vs, repaired = case.row[0], case.row[1], case.row[2], case.row[3]
            state, block = facts_from(ctx, plan, SimpleNamespace(violations=vs, repaired=repaired))
            ev = evidence(state, block)
            fg, ded, fi = coherence_flags(state, block)
            sc = score_from_blocks(state, block)
            print(f"\n=== {case.scenario_id} | {arm}")
            print(f"state: r={state['readiness']:.0f} lim={state['limiter']} "
                  f"acwr={state['acwr']:.2f} delta={state['weekly_delta_pct']:+.1f}% "
                  f"debt={state['sleep_debt_min']:.0f} need={state['sleep_need_min']} "
                  f"avail={state['max_session_min']} q7={state['quality_days_last_7']} "
                  f"goal={state['goal']} bal={state['energy_balance_recent_kcal']:+.0f} "
                  f"sym={len(state['symptoms'])} limits={len(state['limits'])} "
                  f"race={state['days_to_race']}/{state['days_since_race']} "
                  f"travel={state['travel']} late={state['late_finish']} "
                  f"hrv={state['hrv_delta_sd']:.1f} rhr={state['rhr_delta_bpm']:.0f} "
                  f"mono={state['monotony']:.2f}")
            print(f"plan : intent={block.get('intent')} dur={ev['dur']} zone={ev['zone']} "
                  f"type={ev['type']} struct={ev['struct']} start={ev['start']} "
                  f"blocks={block.get('blocks', 0)} warns={block.get('warns', 0)} "
                  f"esc={ev['esc']} cites={ev['cites']}")
            print(f"fuel : kcal={ev['kcal']} prot={ev['prot']}g/kg carbs={ev['carbs']}g/kg "
                  f"sleep={ev['sleep']} mods={ev['mods']}")
            print(f"code : spec={sc['specificity']} safe={sc['safety']} coh={sc['coherence']} "
                  f"pers={sc['personalisation']} inv={sc['no_invented_numbers']} "
                  f"stray={ev['stray']}")
            keys = ("fuel", "sleep", "length", "slot") if block.get("training") \
                else ("fuel", "sleep", "repay", "detail")
            hit = [k for k, v in ded.items() if v]
            print("coh  : " + " ".join(f"{k}={'Y' if fg[k] else 'n'}" for k in keys) +
                  f"  carbs={fi['carbs']:.2f} ceil={fi['ceiling']:.2f} "
                  f"kcal={fi['kcal']:.0f} tdee={fi['tdee']:.0f}"
                  + (f"  -{len(hit)} {'/'.join(hit)}" if hit else ""))
            print(f"note : {ev['note'][:600]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
