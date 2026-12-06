"""Print the state block each scenario actually produces, next to what its assertions demand.

Scenario YAML is authored against a story; this shows the numbers the coach really sees, so a
failing assertion can be classified as bad construction, a grader gap, or a real product defect.
"""
from __future__ import annotations

import sys
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from coach.agents.prompts import state_view                      # noqa: E402
from coach.eval.scenarios import DEFAULT_END, load, run_scenario  # noqa: E402
from coach.features import build_context                          # noqa: E402
from coach.eval.scenarios import scenario_db                       # noqa: E402

FIELDS = ("readiness", "limiter", "acwr", "weekly_delta_pct", "weekly_load",
          "prev_weekly_load", "week_to_date_load", "monotony", "quality_days_last_7",
          "rhr_delta_bpm", "hrv_delta_sd", "alcohol_units_recent", "sleep_last_min",
          "sleep_debt_min", "max_session_min", "symptoms", "days_to_race", "days_since_race",
          "late_finish", "travel")

def _flags(argv: list[str]) -> tuple[str, int, list[str]]:
    """`--arm` / `--seed` mirror `coach eval`, everything else is a scenario id to filter on."""
    arm, seed, only = "full", 7, []
    it = iter(argv)
    for a in it:
        if a == "--arm":
            arm = next(it)
        elif a == "--seed":
            seed = int(next(it))
        else:
            only.append(a)
    return arm, seed, only


ARM, SEED, ONLY = _flags(sys.argv[1:])

for sc in load(ROOT / "data" / "scenarios"):
    if ONLY and sc.id not in ONLY:
        continue
    decision = DEFAULT_END + timedelta(days=sc.decision_day)
    db = scenario_db(sc, end=DEFAULT_END, indexed=True)
    st = state_view(build_context(db, decision))
    case = run_scenario(sc, ARM, end=DEFAULT_END, db=db, seed=SEED)
    fails = [a["expr"] + " :: " + a["detail"] for a in case.assertions if not a["ok"]]
    print(f"\n=== {sc.id}  [{decision.strftime('%a %Y-%m-%d')}] persona={sc.persona}")
    print("    state: " + " ".join(f"{k}={st.get(k)}" for k in FIELDS if k in st))
    print(f"    plan : grade={case.grade} class={case.action_class} want={case.expected_class}"
          f" intent={case.intent} session={case.session} repaired={case.repaired}"
          f" blocks={case.blocks}")
    for f in fails:
        print(f"    FAIL {f}")
    for n in case.notes:
        print(f"    note: {n}")
