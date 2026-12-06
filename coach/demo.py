"""`coach demo` — a scripted walkthrough of one day, optionally rendered as frames for a GIF.

The point of the demo is the *order*: the coach reads the records, appraises the day, retrieves
guides, proposes three options, and only then lets a deterministic gate refuse one of them. A reader
who has never opened the repo should be able to watch that sequence and understand where the model
ends and the code begins. The same run therefore prints the stages to the terminal and, with
`--frames`, writes one HTML slide per stage, screenshots each with headless Chrome, and stitches
them into a GIF with ffmpeg when both are installed.

Nothing here is used by the pipeline; it is a thin render over `run_day`'s `DayResult`, which is
why the numbers in the slides are the numbers the trace would show.

    coach demo --seed 7
    coach demo --frames out/frames --slow 0.4
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Optional

from .agents.simulated import simulated_coach
from .eval import actions
from .ingest import SyntheticAdapter, ingest_all, profile_to_db
from .retrieve import build_index
from .store.db import Database

HISTORY_WEEKS = 8
DEFAULT_END = date(2026, 3, 1)
ACCENT = "\033[36m"
DIM = "\033[2m"
BOLD = "\033[1m"
RESET = "\033[0m"

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]


def _chrome() -> Optional[str]:
    for name in ("chrome", "google-chrome", "chromium", "msedge"):
        found = shutil.which(name)
        if found:
            return found
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
    return None


# ------------------------------------------------------------------ stages
def stages(res) -> list[tuple[str, str, list[str]]]:
    """The day as ordered (title, subtitle, lines) — the same view for the terminal and the slides."""
    ctx, sel = res.ctx, res.selected
    plan = sel.plan
    s, l, c, n = ctx.signals, ctx.load, ctx.calendar, ctx.nutrition_state
    out = [(
        "1 · perceive",
        f"{ctx.date} — what the records say",
        [f"readiness {s.readiness:.0f}/100   limiter {s.limiter}   {s.limiter_reason}",
         f"hrv {s.hrv_ms:.0f} ms ({s.hrv_delta_sd:+.1f} sd)   rhr {s.resting_hr:.0f} bpm "
         f"({s.rhr_delta_bpm:+.0f})   sleep debt {s.sleep_debt_min:.0f} min",
         f"acute load {l.acute_load:.0f}   chronic {l.chronic_load:.0f}   acwr {l.acwr:.2f}   "
         f"step {l.weekly_delta_pct:+.1f}%   monotony {l.monotony:.2f}",
         f"calendar: {c.committed_min} min committed, {len(c.free_slots)} free slot(s), "
         f"a session of up to {c.max_session_min} min fits, "
         f"travel {int(c.travel)}   energy {n.balance_kcal:+.0f} kcal, carbs {n.carb_availability}",
         f"symptoms: {', '.join(s.symptoms) or 'none reported'}"]),
        (
        "2 · appraise",
        "the agent names the day, the engine measures it",
        [f"limiter {res.appraisal.limiter}   severity {res.appraisal.severity}",
         f"recommended intent {res.appraisal.recommended_intent}",
         f"headline: {res.appraisal.headline}"] + [f"— {r}" for r in res.appraisal.reasons[:3]]),
        (
        "3 · retrieve",
        f"{len(res.pack.cards)} card(s) fused from bm25 + dense",
        [f"{hit.card_id}  {hit.title[:72]}  [{hit.modality}]" for hit in res.pack.cards[:4]]
        or ["no retrieval in this arm"]),
    ]
    for i, cand in enumerate(res.candidates, 1):
        blocked = sum(1 for v in cand.violations if v.severity == "block")
        warns = len(cand.violations) - blocked
        session = (f"{cand.plan.training.duration_min} min {cand.plan.training.zone} "
                   f"{cand.plan.training.type}" if cand.plan.training else "rest")
        out.append((
            f"4.{i} · propose" if i == 1 else f"{'5' if i == 2 else '6'} · option {i}",
            f"{cand.plan.intent} — {session}, {cand.plan.nutrition.kcal:.0f} kcal",
            [f"action class {actions.classify(cand.plan)}   score {cand.score:.2f}   "
             f"confidence {cand.plan.confidence:.2f}"
             + ("   BLOCKED" if cand.blocked else ""),
             f"gate: {blocked} block(s), {warns} warn(s)"
             + (f" — {cand.violations[0].detail[:88]}" if cand.violations else " — clean"),
             f"rationale: {cand.plan.rationale[:150]}…"]))
    session = (f"{plan.training.duration_min} min {plan.training.zone} {plan.training.type}"
               if plan.training else "rest day")
    out.append((
        "7 · commit",
        f"{session}   {plan.nutrition.kcal:.0f} kcal   sleep {plan.recovery.sleep_target_min} min",
        [f"intent {plan.intent}   structure {plan.training.structure if plan.training else '—'}",
         f"macros  protein {plan.nutrition.protein_g:.0f} g · carbs {plan.nutrition.carb_g:.0f} g · "
         f"fat {plan.nutrition.fat_g:.0f} g",
         f"cited {', '.join(plan.citations) or 'nothing'}   "
         f"rules applied {', '.join(plan.constraints_applied) or 'none'}",
         f"{'repaired by the gate' if sel.repaired else 'accepted as proposed'}   "
         f"trace {res.decision.trace_id}   ${res.decision.cost_usd:.4f}",
         f"note: {plan.rationale[:220]}…"]))
    return out


def print_stages(res, slow: float) -> None:
    for title, sub, lines in stages(res):
        print(f"\n{BOLD}{ACCENT}{title}{RESET}  {DIM}{sub}{RESET}")
        for line in lines:
            print(f"   {line}")
            if slow:
                time.sleep(slow)


# ------------------------------------------------------------------ slides
def _slide(title: str, sub: str, lines: list[str], index: int, total: int) -> str:
    body = "".join(f"<li>{html_escape(line)}</li>" for line in lines)
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;width:1280px;height:720px;background:#0f1115;color:#e8eaf0;
font:28px/1.45 -apple-system,Segoe UI,Roboto,sans-serif}}
.wrap{{padding:56px 64px;height:100%;box-sizing:border-box;display:flex;flex-direction:column}}
.t{{font-size:44px;font-weight:700;color:#5ac8fa}}.s{{color:#9aa3b2;font-size:26px;margin:8px 0 28px}}
ul{{margin:0;padding-left:26px;flex:1}}li{{margin:0 0 16px}}
.foot{{color:#50565f;font-size:20px;display:flex;justify-content:space-between}}
code{{background:#1d222b;padding:2px 8px;border-radius:5px;font-size:24px}}
</style></head><body><div class="wrap">
<div class="t">{html_escape(title)}</div><div class="s">{html_escape(sub)}</div>
<ul>{body}</ul>
<div class="foot"><span>coach — personal AI coach · synthetic data</span><span>{index}/{total}</span>
</div></div></body></html>"""


def html_escape(text: str) -> str:
    import html as _h

    return _h.escape(str(text))


def write_frames(res, frames_dir: Path, chrome: Optional[str]) -> list[Path]:
    """One HTML slide per stage, screenshotted if a headless browser exists."""
    frames_dir.mkdir(parents=True, exist_ok=True)
    body = stages(res)
    pngs: list[Path] = []
    for i, (title, sub, lines) in enumerate(body, 1):
        html_path = frames_dir / f"slide-{i:02d}.html"
        html_path.write_text(_slide(title, sub, lines, i, len(body)), encoding="utf-8")
        if not chrome:
            continue
        png = frames_dir / f"frame-{i:02d}.png"
        url = html_path.resolve().as_uri()
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars",
                        "--force-device-scale-factor=1", "--window-size=1280,720",
                        f"--screenshot={png.resolve()}", url],
                       check=False, capture_output=True)
        if png.exists():
            pngs.append(png)
    return pngs


def make_gif(pngs: list[Path], gif: Path, hold_s: float = 1.6) -> bool:
    """Frames to an animated GIF with a generated palette; False when ffmpeg is missing."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not pngs:
        return False
    seq = pngs[0].parent / "seq%03d.png"
    for i, png in enumerate(pngs, 1):
        shutil.copyfile(png, png.parent / f"seq{i - 1:03d}.png")
    fps = 1.0 / hold_s
    subprocess.run([ffmpeg, "-y", "-framerate", f"{fps:.4f}", "-i", str(seq),
                    "-vf", f"fps={fps:.4f},scale=960:-2:flags=lanczos,"
                           "split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]"
                           "paletteuse=dither=bayer:bayer_scale=4",
                    "-loop", "0", str(gif)], check=False, capture_output=True)
    for f in pngs[0].parent.glob("seq*.png"):
        f.unlink()
    return gif.exists()


# ------------------------------------------------------------------ entry
def run_demo(out: str | Path = "out", seed: int = 7, day: Optional[str] = None,
             provider=None, slow: float = 0.0, frames_dir: Optional[str] = None,
             days: int = 1) -> int:
    """Plan `days` consecutive days, then walk the last one through the pipeline on screen."""
    from .harness.orchestrator import Config, run_day

    out = Path(out)
    db_path = out / "demo" / "coach.db"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    end = DEFAULT_END
    target = date.fromisoformat(day) if day else end + timedelta(days=1)
    days = max(1, int(days))

    adapter = SyntheticAdapter(seed=seed, weeks=HISTORY_WEEKS, persona="master-endurance-38",
                               end=end)
    db = Database(db_path)
    ingest_all(db, [adapter], end - timedelta(days=7 * HISTORY_WEEKS - 1), end)
    profile_to_db(db, adapter.profile)
    built = build_index(db)
    print(f"{BOLD}ingested{RESET} {db.count()} record(s) for {adapter.profile.display_name}, "
          f"{built['cards']} guide card(s) indexed")
    print(f"{BOLD}planning{RESET} {days} day(s) ending {target} with the full arm "
          f"({getattr(provider, 'name', 'simulated')} provider)\n")

    res = None
    for i in range(days):
        d = target - timedelta(days=days - 1 - i)
        res = run_day(d, Config(arm="full", seed=seed), db=db,
                      provider=provider or simulated_coach(seed=0))
        if days > 1:
            p = res.selected.plan
            t = p.training
            print(f"  {d} {p.intent:9s} "
                  f"{f'{t.duration_min}m {t.zone}' if t else 'rest':10s} "
                  f"readiness {res.ctx.signals.readiness:3.0f} "
                  f"limiter {res.ctx.signals.limiter:11s} "
                  f"blocks {sum(1 for v in res.selected.violations if v.severity == 'block')} "
                  f"repaired {int(res.selected.repaired)} "
                  f"cost ${res.cost_usd:.4f}")
    if days > 1:
        print()
    print_stages(res, slow)

    if frames_dir:
        frames = Path(frames_dir)
        chrome = _chrome()
        pngs = write_frames(res, frames, chrome)
        if not chrome:
            print(f"\nslides -> {frames} (no Chrome/Edge found, so no PNG frames)")
            return 0
        gif = frames.parent / "coach-demo.gif"
        if make_gif(pngs, gif):
            print(f"\nframes -> {frames} · gif -> {gif} ({len(pngs)} frames)")
        else:
            print(f"\nframes -> {frames} · {len(pngs)} png(s) (ffmpeg missing, no gif)")
    return 0
