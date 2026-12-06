"""Readiness: an explainable penalty budget. Every point deducted is attributable."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Limiter = Literal["sleep", "autonomic", "load", "life_stress", "nutrition", "none"]

MAX_PENALTY = {
    "hrv": 24, "rhr": 30, "sleep": 26, "acwr": 20, "monotony": 12,
    "delta": 15, "life": 15, "energy": 12, "symptom": 45,
}


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def penalties(
    hrv_delta_sd: float = 0.0,
    rhr_delta_bpm: float = 0.0,
    sleep_debt_min: float = 0.0,
    sleep_min_last: int = 480,
    sleep_need_min: int = 480,
    acwr: float = 1.0,
    monotony: float = 1.0,
    weekly_delta_pct: float = 0.0,
    meeting_min: int = 0,
    travel: bool = False,
    late_finish: bool = False,
    balance_kcal: float = 0.0,
    protein_per_kg: float = 1.6,
    alcohol_units: float = 0.0,
    symptoms: list[str] | None = None,
) -> dict[str, float]:
    p: dict[str, float] = {}
    p["hrv"] = round(clamp(-hrv_delta_sd, 0, 3.0) / 3.0 * MAX_PENALTY["hrv"], 1)
    p["rhr"] = round(clamp(rhr_delta_bpm, 0, 12.0) / 12.0 * MAX_PENALTY["rhr"], 1)
    debt = round(clamp(sleep_debt_min, 0, 600) / 600 * (MAX_PENALTY["sleep"] - 8), 1)
    acute = round(clamp(sleep_need_min - sleep_min_last, 0, 180) / 180 * 8, 1)
    p["sleep"] = round(min(MAX_PENALTY["sleep"], debt + acute), 1)
    p["acwr"] = round(clamp((acwr - 1.5) * 40, 0, MAX_PENALTY["acwr"]), 1)
    p["monotony"] = round(clamp((monotony - 2.0) * 6, 0, MAX_PENALTY["monotony"]), 1)
    p["delta"] = round(clamp((weekly_delta_pct - 15.0) * 1.5, 0, MAX_PENALTY["delta"]), 1)
    life = clamp((meeting_min - 360) / 360 * 8, 0, 8) + (6 if travel else 0) + (
        4 if late_finish else 0)
    p["life"] = round(clamp(life, 0, MAX_PENALTY["life"]), 1)
    deficit = clamp(-balance_kcal, 0, 700) / 700 * 9
    protein = clamp((1.4 - protein_per_kg), 0, 1.0) * 3
    alcohol = clamp(alcohol_units, 0, 8) * 0.35
    p["energy"] = round(clamp(deficit + protein + alcohol, 0, MAX_PENALTY["energy"]), 1)
    p["symptom"] = round(min(MAX_PENALTY["symptom"], 15.0 * len(symptoms or [])), 1)
    return p


RED_FLAGS = {
    "chest pain", "chest tightness", "blood in urine", "faint", "syncope",
    "resting tachycardia", "breathlessness", "palpitations at rest",
    "fever", "temperature above 38",
}


def limiter_for(p: dict[str, float]) -> tuple[Limiter, str]:
    groups = {
        "sleep": p.get("sleep", 0),
        "autonomic": p.get("hrv", 0) + p.get("rhr", 0) + p.get("symptom", 0),
        "load": p.get("acwr", 0) + p.get("monotony", 0) + p.get("delta", 0),
        "life_stress": p.get("life", 0),
        "nutrition": p.get("energy", 0),
    }
    top = max(groups, key=lambda k: groups[k])
    if groups[top] < 6:
        return "none", "no dominant limiter; normal progression available"
    reasons = {
        "sleep": f"sleep debt costs {p.get('sleep',0):.0f} of 100 readiness points",
        "autonomic": (
            f"autonomic markers cost {groups['autonomic']:.0f} readiness points "
            f"(hrv {p.get('hrv',0):.0f}, rhr {p.get('rhr',0):.0f}, symptoms {p.get('symptom',0):.0f})"
        ),
        "load": (
            f"load structure costs {groups['load']:.0f} readiness points "
            f"(acwr {p.get('acwr',0):.0f}, monotony {p.get('monotony',0):.0f}, "
            f"step-up {p.get('delta',0):.0f})"
        ),
        "life_stress": f"schedule load costs {p.get('life',0):.0f} readiness points",
        "nutrition": f"energy availability costs {p.get('energy',0):.0f} readiness points",
    }
    return top, reasons[top]


def readiness_score(p: dict[str, float]) -> float:
    return round(clamp(100.0 - sum(p.values()), 0.0, 100.0), 1)


def has_red_flag(symptoms: list[str] | None) -> str | None:
    for s in symptoms or []:
        low = s.lower()
        for flag in RED_FLAGS:
            if flag in low:
                return s
    return None
