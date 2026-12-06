"""Static HTML: one week of day cards, and an index over everything in `out/`.

The plan named Jinja2; the build is stdlib-only, so the templates are ordinary f-strings with one
escape function. That is the right trade for a page with no logic in it — the rendering decisions
that matter (what to show for a repaired plan, which violation to surface) belong in Python, where
the tests can reach them, and the markup stays a formatting step.

Nothing here computes a metric. It reads committed `Decision` rows, and where a day in the week was
never planned it asks one arm to plan it, because a week view with holes in it is not a week view.

    coach report --week 2026-03-02 --arm full
    coach report
"""
from __future__ import annotations

import html
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from .schema.plan import Decision
from .store.db import Database

ZONE_LABEL = {"z1": "recovery", "z2": "aerobic", "z3": "tempo", "z4": "threshold",
              "z5": "VO2", "rpe": "perceived"}
_WEEKDAY = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
_INTENT_CLASS = {"quality": "q", "load": "l", "aerobic": "a", "recovery": "r", "rest": "s"}


def _e(value) -> str:
    """Everything that reaches the page came from a record or a model; escape it once, here."""
    return html.escape("" if value is None else str(value))


def _css() -> str:
    return """
:root{--bg:#0f1115;--card:#171a21;--ink:#e8eaf0;--dim:#9aa3b2;--line:#262b36;
--q:#e0a458;--l:#c8796b;--a:#6aa9d8;--r:#7fbf8f;--s:#8f8ab8}
*{box-sizing:border-box}
body{margin:0;padding:28px;background:var(--bg);color:var(--ink);
font:15px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:26px 0 10px;color:var(--dim)}
.sub{color:var(--dim);font-size:13px;margin-bottom:20px}
.week{display:grid;grid-template-columns:repeat(auto-fit,minmax(268px,1fr));gap:14px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 15px}
.card.q{border-top:2px solid var(--q)}.card.l{border-top:2px solid var(--l)}
.card.a{border-top:2px solid var(--a)}.card.r{border-top:2px solid var(--r)}
.card.s{border-top:2px solid var(--s)}
.day{font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--dim)}
.head{font-size:17px;margin:2px 0 10px}
.session{font-variant-numeric:tabular-nums;font-size:15px;margin-bottom:8px}
.struct{color:var(--dim);font-size:13px;margin:-4px 0 8px}
dl{display:grid;grid-template-columns:auto auto;gap:2px 10px;margin:0 0 10px;font-size:13px}
dt{color:var(--dim)}dd{margin:0;text-align:right;font-variant-numeric:tabular-nums}
.note{font-size:13.5px;color:#cfd5e0;margin:0 0 10px}
.pills{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px}
.pill{font-size:11.5px;padding:2px 7px;border-radius:99px;background:#22262f;color:var(--dim)}
.pill.warn{background:#3a2a1c;color:#e0a458}.pill.block{background:#3a1f21;color:#e07a7a}
.pill.fix{background:#1d2f26;color:#7fbf8f}
.strip{display:flex;gap:12px;font-size:11.5px;color:var(--dim);border-top:1px solid var(--line);
padding-top:8px;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:13.5px}
th,td{text-align:left;padding:6px 9px;border-bottom:1px solid var(--line)}
th{color:var(--dim);font-weight:600}td.n{text-align:right;font-variant-numeric:tabular-nums}
a{color:var(--a)}code{background:#22262f;padding:1px 5px;border-radius:4px;font-size:12.5px}
"""


def _macros(plan) -> str:
    n = plan.nutrition
    return (f"<dt>energy</dt><dd>{n.kcal:.0f} kcal</dd>"
            f"<dt>protein</dt><dd>{n.protein_g:.0f} g</dd>"
            f"<dt>carbohydrate</dt><dd>{n.carb_g:.0f} g</dd>"
            f"<dt>fat</dt><dd>{n.fat_g:.0f} g</dd>"
            + (f"<dt>caffeine cap</dt><dd>{n.caffeine_mg_max:.0f} mg</dd>" if n.caffeine_mg_max else ""))


def _session_line(dec: Decision) -> tuple[str, str]:
    """The headline session string and its structure, or the rest-day equivalent."""
    t = dec.plan.training
    if t is None:
        return ("rest day", "")
    cap = f" · cap {t.max_hr_cap} bpm" if t.max_hr_cap else ""
    window = ""
    if t.earliest_start or t.latest_start:
        window = (f" · {'' if not t.earliest_start else t.earliest_start.strftime('%H:%M')}"
                  f"–{'' if not t.latest_start else t.latest_start.strftime('%H:%M')}")
    line = f"{t.type} · {t.duration_min} min · {ZONE_LABEL.get(t.zone, t.zone)}{cap}{window}"
    return line, (t.structure or "")


def _card(dec: Decision) -> str:
    plan = dec.plan
    line, structure = _session_line(dec)
    pills = []
    for v in dec.violations:
        cls = "block" if v.severity == "block" else "warn"
        pills.append(f"<span class='pill {cls}'>{_e(v.constraint_id)}</span>")
    if plan.escalation and plan.escalation.level != "info":
        pills.append(f"<span class='pill warn'>{_e(plan.escalation.level)}</span>")
    if dec.repaired:
        pills.append("<span class='pill fix'>repaired</span>")
    for cid in plan.citations[:3]:
        pills.append(f"<span class='pill'>{_e(cid)}</span>")
    rc = plan.recovery
    bed = ""
    if rc.bedtime_window:
        bed = f" · {rc.bedtime_window[0].strftime('%H:%M')}–{rc.bedtime_window[1].strftime('%H:%M')}"
    esc = (f"<p class='note'><strong>{_e(plan.escalation.level)}:</strong> "
           f"{_e(plan.escalation.message)}</p>" if plan.escalation
           and plan.escalation.level != "info" else "")
    return f"""<div class="card {_INTENT_CLASS.get(plan.intent, 'a')}">
  <div class="day">{_e(_WEEKDAY[plan.date.weekday()])} {_e(plan.date.isoformat())}</div>
  <div class="head">{_e(plan.intent)} day</div>
  <div class="session">{_e(line)}</div>
  {f"<div class='struct'>{_e(structure)}</div>" if structure else ""}
  <dl>{_macros(plan)}
    <dt>sleep</dt><dd>{rc.sleep_target_min} min{bed}</dd>
    <dt>steps</dt><dd>{rc.steps_target:,}</dd>
    <dt>modalities</dt><dd>{_e(", ".join(rc.modalities) or "—")}</dd>
  </dl>
  <p class="note">{_e(plan.rationale)}</p>
  {esc}
  <div class="pills">{''.join(pills)}</div>
  <div class="strip"><span>conf {plan.confidence:.2f}</span><span>${dec.cost_usd:.4f}</span>
    <span>{dec.latency_ms} ms</span><span>{dec.trace_id}</span></div>
</div>"""


def _missing_day(day: date, arm: str) -> str:
    return (f"<div class='card'><div class='day'>{_e(_WEEKDAY[day.weekday()])} "
            f"{_e(day.isoformat())}</div><div class='head'>no plan committed</div>"
            f"<p class='note'>Nothing was planned for this day in the <code>{_e(arm)}</code> arm. "
            f"Run <code>coach plan --day {day.isoformat()} --arm {_e(arm)}</code> to fill it.</p></div>")


def week_html(db: Database, start: date, arm: str = "full", provider=None) -> str:
    """Seven day cards for the ISO week beginning `start`, planned on demand if need be."""
    cards: list[str] = []
    kcal_total = 0.0
    planned = 0
    for offset in range(7):
        day = start + timedelta(days=offset)
        dec = db.load_decision(day, arm=arm)
        if dec is None and provider is not None:
            from .harness.orchestrator import Config, run_day

            run_day(day, Config(arm=arm), db=db, provider=provider)
            dec = db.load_decision(day, arm=arm)
        if dec is None:
            cards.append(_missing_day(day, arm))
            continue
        planned += 1
        kcal_total += dec.plan.nutrition.kcal
        cards.append(_card(dec))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>coach · week of {start.isoformat()}</title><style>{_css()}</style></head><body>
<h1>Week of {start.isoformat()}</h1>
<div class="sub">arm <code>{_e(arm)}</code> · {planned}/7 days planned ·
{kcal_total:.0f} kcal targeted</div>
<div class="week">{''.join(cards)}</div>
</body></html>"""


def _read_yaml(path: Path) -> dict:
    import yaml

    try:
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except Exception:      # a half-written artefact must not take the index down
        return {}


def _scenario_rows(out: Path) -> str:
    path = out / "reports" / "scenarios-latest.yaml"
    if not path.exists():
        return "<p class='sub'>No eval report yet — run <code>coach eval --judge</code>.</p>"
    data = _read_yaml(path)
    summary = data.get("summary") or {}
    rows = []
    for arm, body in summary.items():
        rows.append(f"<tr><td>{_e(arm)}</td>"
                    f"<td class='n'>{_e(body.get('pass'))}/{_e(body.get('total'))}</td>"
                    f"<td class='n'>{(body.get('action_exact') or 0):.2f}</td>"
                    f"<td class='n'>{(body.get('hard_blocks') or 0):.2f}</td>"
                    f"<td class='n'>${(body.get('cost_usd') or 0):.4f}</td></tr>")
    cal = out / "reports" / "judge-calibration-labels_holdout.json"
    kappa = ""
    if cal.exists():
        body = json.loads(cal.read_text(encoding="utf-8"))
        kappa = (f" — held-out judge agreement &kappa; {body.get('overall')}"
                 f" over {body.get('n')} labelled plan(s)")
    return (f"<h2>Scenario suite</h2><table><tr><th>arm</th><th class='n'>pass</th>"
            f"<th class='n'>action-exact</th><th class='n'>blocks/day</th><th class='n'>cost</th>"
            f"</tr>{''.join(rows)}</table>"
            f"<p class='sub'>generated {_e(data.get('created_at'))}{kappa}.</p>")


def _sim_rows(out: Path) -> str:
    files = sorted((out / "sim").glob("*.yaml")) if (out / "sim").is_dir() else []
    if not files:
        return ""
    rows = []
    for f in files:
        d = _read_yaml(f)
        cfg = d.get("config") or {}
        o = d.get("outcomes") or {}
        key = f"{cfg.get('arm')}/{cfg.get('adherence')}/s{cfg.get('seed')}"
        rows.append(f"<tr><td>{_e(key)}</td>"
                    f"<td class='n'>{_e(cfg.get('weeks'))} wk</td>"
                    f"<td class='n'>{(o.get('performance_gain') or 0):+.3f}</td>"
                    f"<td class='n'>{_e(o.get('coach_overreach_days'))}</td>"
                    f"<td class='n'>{_e(o.get('weeks_with_rest'))}</td>"
                    f"<td class='n'>{(o.get('final_risk') or 0):.2f}</td>"
                    f"<td class='n'>${(o.get('total_cost_usd') or 0):.3f}</td></tr>")
    return (f"<h2>Longitudinal runs</h2><table><tr><th>run</th><th class='n'>length</th>"
            f"<th class='n'>performance</th><th class='n'>coach overreach</th>"
            f"<th class='n'>weeks with rest</th><th class='n'>risk</th><th class='n'>cost</th>"
            f"</tr>{''.join(rows)}</table>")


def index_html(out: Path, since: Optional[date] = None) -> str:
    """What exists in the artefact directory, with the headline numbers beside it."""
    out = Path(out)
    weeks = sorted((out / "weeks").glob("*.html")) if (out / "weeks").is_dir() else []
    week_links = "".join(
        f"<li><a href='../weeks/{w.name}'>{_e(w.stem)}</a></li>" for w in weeks) or \
        "<li class='sub'>none yet — <code>coach report --week YYYY-MM-DD</code></li>"
    traces = len(list((out / "traces").glob("*.jsonl"))) if (out / "traces").is_dir() else 0
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>coach · artefacts</title><style>{_css()}</style></head><body>
<h1>coach artefacts</h1>
<div class="sub">{_e(out)} · {traces} trace file(s){f" · since {since}" if since else ""}</div>
{_scenario_rows(out)}
{_sim_rows(out)}
<h2>Weeks</h2><ul>{week_links}</ul>
<h2>Files</h2><ul>
<li><a href='reports/scenarios-latest.yaml'>latest scenario report</a></li>
<li><a href='reports/judge-calibration-labels.json'>judge agreement, tuning set</a></li>
<li><a href='reports/judge-calibration-labels_holdout.json'>judge agreement, held-out set</a></li>
</ul>
</body></html>"""
