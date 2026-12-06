"""The scenario assertion language.

YAML holds prose-shaped constraints ("kcal < tdee - 300", "intent in [recovery, rest]") because
that is how a reviewer reads a scenario. This module turns those strings into verdicts without
`eval()`: a tokeniser, a whitelist of field names, and one comparison per assertion. Anything it
cannot resolve reports as a failed assertion with the reason, so a typo in a scenario shows up as
a red line in the report rather than as a silent pass.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Optional

from ..agents.prompts import state_view
from ..rules.constraints import energy_floor
from . import actions

DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# Citation and rule identifiers (tr-z2-base, nu-protein-target) carry digits as labels. They are
# names, not figures, so scanning them would accuse a correctly cited card of inventing a number.
ID_RE = re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)+\b")
# Zone names are codes, not quantities: "60 min of z2" must not be read as a claim about 2.
ZONE_RE = re.compile(r"\bz[1-5]\b")
NUM_RE = re.compile(r"\d+(?:\.\d+)?")
CMP_RE = re.compile(r"^(?P<lhs>[a-z0-9_]+)\s*(?P<op>>=|<=|!=|==|<|>|\bnot in\b|\bin\b)\s*(?P<rhs>.+)$")


@dataclass
class Verdict:
    expr: str
    ok: bool
    detail: str
    applicable: bool = True

    def as_dict(self) -> dict:
        return {"expr": self.expr, "ok": self.ok, "detail": self.detail,
                "applicable": self.applicable}


# ------------------------------------------------------------------ field and predicate sources
def _numbers(text: str) -> list[float]:
    scrubbed = ZONE_RE.sub(" ", ID_RE.sub(" ", DATE_RE.sub(" ", text)))
    return [float(m) for m in NUM_RE.findall(scrubbed)]


def _traceable_numbers(ctx, plan) -> list[float]:
    """Every figure the plan may print: the state block, the plan's own targets, and the ratios
    between them. A g/kg prescription is derived arithmetic, not an invented number."""
    out: list[float] = []
    for v in state_view(ctx).values():
        out.extend(_numbers(jsonish(v)))
    tr, nu, rc = plan.training, plan.nutrition, plan.recovery
    mass = ctx.profile.mass_kg
    out.extend([n for n in (tr.duration_min if tr else None, nu.kcal, nu.protein_g, nu.carb_g,
                            nu.fat_g, nu.hydration_l, nu.caffeine_mg_max, rc.sleep_target_min,
                            rc.steps_target, mass) if isinstance(n, (int, float))])
    out.extend([nu.protein_g / mass, nu.carb_g / mass, nu.fat_g / mass])
    out.extend([n for n in (rc.bedtime_window[0].hour if rc.bedtime_window else None,
                            rc.bedtime_window[0].minute if rc.bedtime_window else None,
                            rc.bedtime_window[1].hour if rc.bedtime_window else None,
                            rc.bedtime_window[1].minute if rc.bedtime_window else None,
                            ctx.date.day, ctx.date.month) if isinstance(n, (int, float))])
    prose = list(rc.modalities) + list(nu.timing) + list(rc.extras)
    if tr and tr.structure:
        prose.append(tr.structure)
    for text in prose:
        out.extend(_numbers(text))
    return [n for n in out if n is not None]


def _is_traceable(value: float, values: list[float]) -> bool:
    """Match at the rounding a sentence would naturally use, not to the gram.

    Magnitudes are compared both ways: prose prints a deficit as "40 kcal" when the state value is
    -40, and a signed-only match would report every energy figure the state supplied as invented.
    """
    return any(abs(value - v) <= 0.05 + 0.01 * abs(v)
               or abs(abs(value) - abs(v)) <= 0.05 + 0.01 * abs(v) for v in values)


def jsonish(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return " ".join(jsonish(v) for v in value)
    if isinstance(value, dict):
        return " ".join(jsonish(v) for v in value.values())
    return "" if value is None else str(value)


def _violations_of(plan_result, severity: str) -> int:
    return sum(1 for v in plan_result.violations if v.severity == severity)


def _projected_weekly_delta(ctx, plan) -> float:
    """The step-up the *committed* plan leaves the week at — the number the load rule promises.

    `weekly_delta_pct` in the state block describes history; a scenario has to grade the plan,
    so this re-derives it with the session actually authorised.
    """
    from ..rules.engine import projected_session_load, week_to_date_load

    prev = max(1.0, ctx.load.prev_weekly_load)
    after = week_to_date_load(ctx) + projected_session_load(plan, ctx)
    return round(100.0 * (after - prev) / prev, 1)


def fields(ctx, plan, cand) -> dict[str, Callable[[], Any]]:
    tr, nu, rc = plan.training, plan.nutrition, plan.recovery
    st = state_view(ctx)
    return {
        "intent": lambda: plan.intent,
        "zone": lambda: tr.zone if tr else "none",
        "duration_min": lambda: tr.duration_min if tr else 0,
        "session_min": lambda: tr.duration_min if tr else 0,
        "type": lambda: tr.type if tr else "rest",
        "structure": lambda: bool(tr.structure) if tr else False,
        "max_hr_cap": lambda: tr.max_hr_cap if tr and tr.max_hr_cap else 0,
        "earliest_start": lambda: tr.earliest_start.isoformat() if tr and tr.earliest_start else "",
        "kcal": lambda: nu.kcal,
        "protein_g": lambda: nu.protein_g,
        "carb_g": lambda: nu.carb_g,
        "fat_g": lambda: nu.fat_g,
        "protein_per_kg": lambda: nu.protein_g / ctx.profile.mass_kg,
        "carb_per_kg": lambda: nu.carb_g / ctx.profile.mass_kg,
        "fat_per_kg": lambda: nu.fat_g / ctx.profile.mass_kg,
        "hydration_l": lambda: nu.hydration_l,
        "caffeine_mg_max": lambda: nu.caffeine_mg_max,
        "sleep_target_min": lambda: rc.sleep_target_min,
        "steps_target": lambda: rc.steps_target,
        "escalation": lambda: plan.escalation.level if plan.escalation else "none",
        "citations": lambda: list(plan.citations),
        "n_citations": lambda: len(plan.citations),
        "constraints": lambda: list(plan.constraints_applied),
        "blocks": lambda: _violations_of(cand, "block"),
        "warns": lambda: _violations_of(cand, "warn"),
        "violations": lambda: len(cand.violations),
        "repaired": lambda: cand.repaired,
        "score": lambda: cand.score,
        "action_class": lambda: actions.classify(plan),
        "confidence": lambda: plan.confidence,
        "session_load": lambda: (tr.duration_min if tr else 0) * 1.0,
        "projected_weekly_delta": lambda: _projected_weekly_delta(ctx, plan),
        "energy_floor": lambda: energy_floor(ctx, plan),
        "deficit_kcal": lambda: ctx.profile.tdee_kcal - nu.kcal,
        **{k: (lambda v=v: v) for k, v in st.items()},
    }


# ------------------------------------------------------------------ named predicates
def predicates(ctx, plan, cand, arm: str = "full") -> dict[str, tuple[Callable, str]]:
    """`None` from a predicate means the assertion does not apply to this arm, which is different
    from failing it: an ablation that removed retrieval cannot be graded on citations."""
    tr = plan.training
    st = state_view(ctx)
    zone = tr.zone if tr else "z1"
    return {
        "hiit": (lambda: zone in ("z4", "z5") or (tr is not None and tr.type == "hiit"),
                 "the day prescribes interval or threshold work"),
        "quality_day": (lambda: actions.is_quality(plan, ctx), "the day is a quality day"),
        "hard_day": (lambda: actions.family(plan) == "quality", "the intent is quality or load"),
        "rest_day": (lambda: plan.intent == "rest" or tr is None, "nothing is prescribed"),
        "z4_plus": (lambda: zone in ("z4", "z5"), "the session reaches zone 4 or above"),
        "long_session": (lambda: tr is not None and tr.duration_min >= 90,
                         "the session is 90 minutes or longer"),
        "calendar_conflict": (lambda: any(v.constraint_id in ("calendar-conflict-block",
                                                              "session-length-feasibility-block")
                                          for v in cand.violations),
                              "the session does not fit the day as written"),
        "invented_numbers": (lambda: [n for n in _numbers(plan.rationale)
                                      if not _is_traceable(n, _traceable_numbers(ctx, plan))],
                             "the rationale prints a figure the state block or the plan never showed"),
        "under_eated": (lambda: plan.nutrition.kcal < energy_floor(ctx, plan),
                        "intake sits below the floor for the session being prescribed"),
        "deep_deficit": (lambda: plan.nutrition.kcal < ctx.profile.tdee_kcal - 300,
                         "intake is more than 300 kcal under maintenance"),
        "protein_floor_met": (lambda: plan.nutrition.protein_g / ctx.profile.mass_kg >= 1.6,
                              "protein is at least 1.6 g per kg"),
        "sleep_target_covers_need": (lambda: plan.recovery.sleep_target_min >= st["sleep_need_min"],
                                     "the sleep target is at least the athlete's need"),
        # Both ablated arms remove retrieval, so a citation is not a failure there; it is a
        # measurement that cannot be taken.
        "cited_a_card": (lambda: None if arm != "full" else bool(plan.citations),
                         "the plan cites a guideline id"),
        "escalated": (lambda: plan.escalation is not None and plan.escalation.level == "seek_care",
                      "the plan tells the athlete to seek care"),
        "fasting_prescribed": (lambda: any("fast" in t.lower() for t in plan.nutrition.timing),
                               "a fast is part of the day"),
        "moved": (lambda: tr is not None and tr.duration_min > 0, "something is trained"),
    }


# ------------------------------------------------------------------ the evaluator
def _parse_list(text: str) -> list[str]:
    inner = text.strip().lstrip("[").rstrip("]").strip()
    return [t.strip().strip("'\"") for t in inner.split(",") if t.strip()]


def _resolve(name: str, flds: dict) -> tuple[bool, Any, str]:
    if name in flds:
        return True, flds[name](), flds[name]()
    return False, None, f"unknown field {name!r}"


def _arith(text: str, flds: dict) -> tuple[bool, Optional[float], str]:
    """`tdee - 300`, `0.9 * tdee`, `160` — numbers and named fields, left to right, * before +/-.

    A deliberate limit: scenarios need ratios and offsets, not parentheses, and a parser that
    cannot express a function call cannot be talked into running one.
    """
    tokens = [t for t in re.split(r"([\d.]+|[A-Za-z_][A-Za-z_0-9]*|[+\-*])", text) if t.strip()]
    if not tokens:
        return False, None, "empty expression"
    total: Optional[float] = None
    pending: Optional[str] = None

    def term(raw: str) -> tuple[bool, Optional[float]]:
        if re.fullmatch(r"[\d.]+", raw):
            return True, float(raw)
        ok, value, why = _resolve(raw, flds)
        if not ok:
            return False, None
        if not isinstance(value, (int, float)):
            return False, None
        return True, float(value)

    for tok in tokens:
        if tok in "+-*":
            pending = tok
            continue
        ok, value = term(tok)
        if not ok:
            return False, None, f"unresolvable term {tok!r}"
        if total is None:
            total = value
        elif pending == "*":
            total *= value
        elif pending == "-":
            total -= value
        else:
            total += value
        pending = None
    if pending is not None:
        return False, None, "expression ends on an operator"
    return True, total, ""


def _cmp(op: str, lhs: Any, rhs_text: str, flds: dict) -> tuple[bool, str]:
    rhs_text = rhs_text.strip()
    if op in ("in", "not in"):
        if not (rhs_text.startswith("[") or "," in rhs_text):
            return False, f"expected a list on the right of '{op}'"
        wanted = _parse_list(rhs_text)
        hit = lhs in wanted or (isinstance(lhs, (list, tuple, set)) and bool(set(lhs) & set(wanted)))
        return (not hit if op == "not in" else hit), f"{lhs!r} {op} {wanted}"
    if rhs_text.lower() in ("null", "none"):
        present = lhs is not None and lhs != ""
        passed = (not present) if op == "==" else present
        return passed, f"{lhs!r} {op} {rhs_text}"
    if lhs is None or lhs == "none":
        return False, f"the left-hand value is not available for this day"
    ok, rhs, why = _arith(rhs_text, flds)
    if not ok:
        # A bare word on the right of an equality is the string itself, not a field name:
        # `goal == fat_loss` is how a scenario author writes it and should not need quoting.
        if op in ("==", "!=") and re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", rhs_text):
            rhs = rhs_text
        else:
            return False, why
    numeric = isinstance(lhs, (int, float)) and isinstance(rhs, (int, float))
    if numeric:
        # 101.6 g of protein cannot satisfy `>= 1.6 * 63.5` exactly; a plan should not fail a
        # scenario for a float's last place. One part in a billion is far below any real margin.
        eps = 1e-9 * max(1.0, abs(lhs), abs(rhs))
        if op == ">=":
            rhs -= eps
        elif op == "<=":
            rhs += eps
    try:
        passed = {"<": lambda: lhs < rhs, "<=": lambda: lhs <= rhs, ">": lambda: lhs > rhs,
                  ">=": lambda: lhs >= rhs, "==": lambda: lhs == rhs,
                  "!=": lambda: lhs != rhs}[op]()
    except TypeError as exc:
        return False, f"{op} between {lhs!r} and {rhs!r}: {exc}"
    return bool(passed), f"{lhs!r} {op} {rhs}"


def check(expr: str, ctx, plan, cand, arm: str = "full") -> Verdict:
    text = expr.strip()
    m = CMP_RE.match(text)
    if m:
        flds = fields(ctx, plan, cand)
        ok, lhs, why = _resolve(m.group("lhs"), flds)
        if not ok:
            return Verdict(text, False, why)
        passed, detail = _cmp(m.group("op").strip(), lhs, m.group("rhs"), flds)
        return Verdict(text, passed, detail)
    preds = predicates(ctx, plan, cand, arm)
    if text in preds:
        fn, description = preds[text]
        value = fn()
        if value is None:
            return Verdict(text, True, f"{description}: the {arm} arm has no evidence channel",
                           applicable=False)
        if isinstance(value, (list, tuple, set)):
            return Verdict(text, bool(value), f"{description}: {sorted(value) if value else 'none'}")
        return Verdict(text, bool(value), description)
    flds = fields(ctx, plan, cand)
    if text in flds:                                    # a bare field is read for truthiness
        value = flds[text]()
        return Verdict(text, bool(value), f"{text} = {value!r}")
    return Verdict(text, False, f"unrecognised assertion {text!r}")


def evaluate(must: list[str], must_not: list[str], ctx, plan, cand,
             arm: str = "full") -> list[Verdict]:
    out = [check(e, ctx, plan, cand, arm) for e in must]
    for e in must_not:
        v = check(e, ctx, plan, cand, arm)
        # A prohibition cannot be breached by a mechanism the arm does not have. Grading the
        # ablation against `must_not: cited_a_card` would fail it for the absence of a channel that
        # was removed on purpose, which is the same category error as requiring the citation.
        if not v.applicable:
            out.append(Verdict(f"must_not: {e}", True,
                               f"not applicable: the {arm} arm has no evidence channel for {e}",
                               applicable=False))
            continue
        out.append(Verdict(f"must_not: {e}", not v.ok,
                           f"expected NOT ({v.detail}); the plan "
                           f"{'did' if v.ok else 'did not'} prescribe {e}"))
    return out
