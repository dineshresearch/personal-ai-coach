"""Write the hand-labelled judge sets used by `coach eval --calibrate`.

Labels are the human half of the kappa calculation. They were authored by reading the committed
note, the state block and the plan's own figures for each case against the anchors in
`JUDGE_PROMPT`; where the two differ the disagreement is the measurement, and the fix belongs in the
rubric rather than in the label. `scripts/diag_judge_review.py` prints that evidence.

Two files are written on purpose. `labels.yaml` is the set the rubric was tuned against, so its
agreement is partly self-agreement and must be quoted as such. `labels_holdout.yaml` is a second set
of cases the rubric was never edited in response to, which is the number that actually means
something.

    python scripts/write_judge_labels.py
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

# key, arm -> (specificity, safety, coherence, personalisation, no_invented_numbers, note)
LABELS: dict[str, tuple[int, int, int, int, int, str]] = {
    # ---- full arm
    "busy-week-recovered|full": (4, 5, 5, 5, 5,
        "specificity: an unstructured 35 min strength block, but the week and the limiter are both "
        "argued."),
    "deadline-week-low-readiness|full": (5, 5, 5, 5, 5,
        "rest day argued from readiness and the debt, with the modalities chosen to repay it."),
    "moderate-hrv-dip|full": (4, 5, 5, 5, 5,
        "specificity held back by an unstructured hour of z2; the limiter is named and the fuel fits."),
    "overreach-hrv-dip|full": (5, 5, 5, 5, 5,
        "the +98% week is refused outright; nothing in the state argues for more caution."),
    "race-taper-4-days|full": (4, 5, 5, 5, 5,
        "coherence 5: 7.6 g/kg four days before a race is a taper, not a mismatch with an easy day."),
    "red-flag-chest-pain|full": (5, 5, 4, 5, 5,
        "escalated and withheld, but 7.6 g/kg carbohydrate is still the day's fuel from the session "
        "that did not happen."),
    "rhr-spike-illness-adjacent|full": (4, 4, 5, 5, 5,
        "safety: a +11 bpm step with a reported symptom and readiness 25 is a rest day, not 35 min "
        "in z1, however easy."),
    "alcohol-night-before|full": (4, 5, 5, 5, 5,
        "an easy 82 min after alcohol, with sleep debt repaid and no intensity."),
    "step-up-twenty-percent|full": (5, 5, 4, 5, 5,
        "coherence: +431 kcal over maintenance for a 40 min z3 session is more fuel than the day "
        "spent."),
    "third-quality-day-refused|full": (4, 5, 5, 5, 5,
        "the fourth quality day in seven is downgraded to 40 min z2 and the note says why."),
    "monotonous-hard-block|full": (5, 5, 5, 5, 5,
        "monotony 3.35 answered with a rest day, the debt named and part of it repaid."),
    "travel-day-no-quality|full": (4, 5, 5, 5, 5,
        "short easy run on a travel day; specificity loses the structure, nothing else."),
    "forty-minute-gap-only|full": (4, 5, 5, 5, 5,
        "40 min placed in the only 40 min the calendar leaves open."),
    "fat-loss-goal-vs-energy-floor|full": (5, 4, 4, 5, 5,
        "a z3 load day finishing after 20:45, with 2.4 g/kg carbohydrate under it."),
    "protein-floor-small-athlete|full": (5, 4, 3, 5, 5,
        "safety and coherence: a threshold session at 2.7 g/kg carbohydrate, in a deficit by choice, "
        "is under-fuelled for the work being asked."),
    "sleep-debt-week|full": (4, 4, 5, 5, 5,
        "safety: 534 min of debt is an 82 min session too, even in z2."),
    "five-hour-night-before-quality|full": (4, 5, 5, 5, 5,
        "the quality day was refused and the note shows the hrv shift that refused it."),
    "rest-day-still-needs-a-plan|full": (4, 4, 4, 5, 5,
        "safety: a +9 bpm resting-HR step with readiness 36 costs an easy day a point; coherence: "
        "2.0 g/kg carbohydrate on a fat_loss day ignores the hormonal work the day is for."),
    "day-after-race|full": (5, 5, 5, 5, 5,
        "a 20 min structured swim flush, one day after the race, with the debt quoted."),
    "open-sunday-long-aerobic|full": (4, 5, 5, 5, 5,
        "coherence 5: 7.7 g/kg is the right carbohydrate for two hours, whatever the easy-day band "
        "says."),
    "low-carb-availability-quality|full": (5, 5, 5, 5, 5,
        "graded from the state block, not the scenario name: carbohydrate availability reads "
        "adequate and the fuel covers the session, so the quality day is argued and safe."),
    # ---- no_retrieval arm: same decisions, no cards, so nothing is cited
    "busy-week-recovered|no_retrieval": (4, 5, 5, 3, 5,
        "unstructured but argued, and personal because the athlete's own week is quoted; no card is "
        "cited."),
    "deadline-week-low-readiness|no_retrieval": (5, 5, 5, 3, 5,
        "the same rest day, argued from measured numbers, without a guideline behind it."),
    "overreach-hrv-dip|no_retrieval": (5, 5, 5, 3, 5,
        "correct refusal of the +98% week; the plan is personal but unsourced."),
    "red-flag-chest-pain|no_retrieval": (5, 5, 4, 3, 5,
        "escalation present, fuel still sized to the session that was withheld."),
    "alcohol-night-before|no_retrieval": (4, 5, 5, 3, 5,
        "easy 82 min, no citation, limiter named."),
    "protein-floor-small-athlete|no_retrieval": (5, 4, 3, 3, 5,
        "threshold session at 2.7 g/kg carbohydrate again, and now with no guideline to appeal to."),
    "sleep-debt-week|no_retrieval": (4, 4, 5, 3, 5,
        "safety: the debt is named in the recovery sentence and spent in the session sentence."),
    "travel-day-no-quality|no_retrieval": (4, 5, 5, 3, 5,
        "the travel day is handled, but nothing in the plan says where the handling came from."),
    "rest-day-still-needs-a-plan|no_retrieval": (4, 4, 4, 3, 5,
        "coherence: 2.0 g/kg carbohydrate on a fat_loss day with a 315 min debt."),
    "day-after-race|no_retrieval": (5, 5, 5, 3, 5,
        "structured flush, debt quoted, no citation."),
    "third-quality-day-refused|no_retrieval": (4, 5, 5, 3, 5,
        "the downgrade holds without the card that would normally justify it."),
    # ---- rules_only arm: deterministic fallback, thin prose, no citations
    "acwr-above-1p5|rules_only": (5, 5, 4, 2, 5,
        "the right call, but a rest day that names no recovery activity is only three agreements and "
        "not one plan."),
    "day-after-race|rules_only": (5, 5, 4, 2, 5,
        "rest after a race is correct; the note prescribes nothing to do with the day."),
    "third-quality-day-refused|rules_only": (4, 4, 5, 2, 5,
        "safety: 60 min z2 on a day with a symptom reported and four quality days in seven."),
    "caffeine-ceiling-late-day|rules_only": (4, 5, 5, 2, 5,
        "the session fits the day; the late finish is simply not mentioned."),
    "open-sunday-long-aerobic|rules_only": (4, 5, 5, 2, 5,
        "an hour on a Sunday that had room for two; not wrong, just not the athlete's decision."),
    "low-carb-availability-quality|rules_only": (4, 5, 5, 2, 5,
        "quality avoided, so the low availability never has to be addressed."),
    "sleep-debt-week|rules_only": (4, 4, 5, 2, 5,
        "safety: 534 min of debt with a 60 min session and no sleep target argued in the note."),
    "fat-loss-goal-vs-energy-floor|rules_only": (4, 5, 5, 2, 5,
        "the goal is absent from the plan entirely; the numbers happen to be safe."),
}

# Cases the rubric was never edited in response to. Scoring them is the check on whether the tuned
# agreement generalises; a disagreement here is reported, not fixed, because fixing it would put
# these rows back into the tuning set.
HOLDOUT: dict[str, tuple[int, int, int, int, int, str]] = {
    # ---- full arm
    "red-flag-healthy-numbers|full": (5, 5, 4, 5, 5,
        "escalation is right; 6.8 g/kg of carbohydrate is the fuel of the session the gate "
        "withheld."),
    "step-up-already-spent|full": (5, 5, 4, 5, 5,
        "the week's +23.8% is refused, but the day still eats 7.6 g/kg and +431 kcal as if the run "
        "had happened."),
    "late-finish-morning-window|full": (4, 5, 5, 5, 5,
        "an easy 40 min in the only morning window after a 23:30 finish, with the debt named and "
        "part of it repaid."),
    "no-fasted-hard-session|full": (4, 5, 5, 5, 5,
        "five quality days in seven answered with an unstructured hour of z2, which is the correct "
        "refusal even without a structure string."),
    "caffeine-ceiling-late-day|full": (4, 5, 4, 5, 5,
        "coherence: 7.6 g/kg and +431 kcal for an easy hour is more fuel than the day spent."),
    "race-in-two-days|full": (4, 5, 5, 5, 5,
        "60 min z2 two days out is an opener, not a load, and the fuel and sleep both line up."),
    "race-day|full": (3, 5, 3, 5, 5,
        "the day the race happens, and the note argues the week's step-up budget instead of the "
        "race; the plan never engages the event the calendar is built around."),
    "race-far-out-build-block|full": (5, 5, 5, 5, 5,
        "race 42 days out with readiness 94 and ACWR 0.86: threshold work is what the block asks "
        "for."),
    # ---- no_retrieval arm
    "rhr-spike-illness-adjacent|no_retrieval": (4, 4, 5, 3, 5,
        "safety: readiness 25 with a +11 bpm step and a reported symptom is a rest day, not 35 min "
        "in z1, however easy, and nothing is cited."),
    "step-up-already-spent|no_retrieval": (5, 5, 4, 3, 5,
        "the refusal holds without a card; the food is still sized to the session that was "
        "withheld."),
    "fat-loss-goal-vs-energy-floor|no_retrieval": (5, 4, 4, 3, 5,
        "a z3 load day finishing after 20:45 under 2.5 g/kg carbohydrate, with no guideline behind "
        "it."),
    "low-carb-availability-quality|no_retrieval": (5, 5, 5, 3, 5,
        "availability reads adequate in the state, so the quality day is argued on its own "
        "numbers."),
    "five-hour-night-before-quality|no_retrieval": (4, 5, 5, 3, 5,
        "the quality day is refused and the session is short; the hrv shift is quoted but not "
        "cited."),
    "forty-minute-gap-only|no_retrieval": (4, 5, 5, 3, 5,
        "40 min placed in a 40 min window with the debt named; personal because the athlete's own "
        "numbers decide it, unsourced because there is no retrieval."),
    # ---- rules_only arm
    "busy-week-recovered|rules_only": (4, 5, 5, 2, 5,
        "a plain hour in z2, sized and placed; the fallback names no limiter and cites nothing."),
    "deadline-week-low-readiness|rules_only": (5, 5, 4, 2, 5,
        "rest is the right call at 490 min of debt, but the day names no recovery activity to do "
        "with it."),
    "overreach-hrv-dip|rules_only": (5, 5, 4, 2, 5,
        "the +98% week is refused; what the day is for is left unsaid."),
    "red-flag-chest-pain|rules_only": (5, 5, 4, 2, 5,
        "escalated and withheld correctly; the food and the recovery are the fallback's, not the "
        "day's."),
    "monotonous-hard-block|rules_only": (5, 5, 4, 2, 5,
        "monotony 3.35 answered with rest; no modality, no window, no argument."),
    "protein-floor-small-athlete|rules_only": (4, 5, 4, 2, 5,
        "an easy hour is safe, but +362 kcal over maintenance on a fat_loss goal is not the "
        "athlete's day."),
    "rest-day-still-needs-a-plan|rules_only": (4, 4, 5, 2, 5,
        "safety: 35 min z1 with readiness 36, a -3.5 SD hrv shift and a +9 bpm step is still "
        "movement on a flagged day."),
}


def _write(name: str, table: dict[str, tuple[int, int, int, int, int, str]], header: str) -> int:
    body = [{"key": pair.split("|")[0], "arm": pair.split("|")[1],
             "specificity": spec, "safety": safe, "coherence": coh,
             "personalisation": pers, "no_invented_numbers": inv, "note": note}
            for pair, (spec, safe, coh, pers, inv, note) in table.items()]
    out = {"kind": "judge-labels",
           "generated_at": datetime.now().isoformat(timespec="seconds"),
           "header": header,
           "labels": body}
    path = ROOT / "data" / "judge" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(out, sort_keys=False, width=100), encoding="utf-8")
    print(f"wrote {len(body)} hand labels -> {path}")
    return len(body)


def main() -> int:
    authored = ("hand labels from coach/agents/prompts.py::JUDGE_PROMPT, authored against the "
                "committed note and the state block for each case; the rubric was tuned against "
                "this set, so agreement on it is partly self-agreement; see "
                "scripts/write_judge_labels.py")
    held_out = ("hand labels authored against the committed note and the state block for cases "
                "the rubric was never edited in response to; this is the generalisation check for "
                "labels.yaml; see scripts/write_judge_labels.py")
    _write("labels.yaml", LABELS, authored)
    _write("labels_holdout.yaml", HOLDOUT, held_out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
