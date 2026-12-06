"""A two-variable training-response model: the physiology the coach is not shown.

The coach only ever sees the records this emits (HRV, RHR, sleep, workouts). What it cannot see
is the latent fitness/fatigue pair that produces them. That separation is the point: if the
"healthy" story the agent reads were the same object as the adaptation model, a good-looking
plan would be true by construction rather than by consequence.

Fitness, fatigue and risk are normalized to 0..1 and move on different clocks, which is the
Banister impulse-response shape the training literature uses: acute fatigue clears in days, chronic
fitness accrues and decays over weeks.
"""
from __future__ import annotations

from dataclasses import dataclass, field


def _clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


# Daily time constants. Fatigue clears roughly six times faster than fitness decays. Adaptation is
# multiplied by the fitness the athlete does *not* have yet, so a season plateaus instead of climbing
# to 1.0: the same week buys less the closer the athlete already is to their ceiling.
FITNESS_DECAY = 0.020
FATIGUE_DECAY = 0.115
FITNESS_GAIN = 0.045
FATIGUE_GAIN = 0.055
# A hard session buys more fitness per unit load and much more fatigue per unit load.
QUALITY_ADAPTATION_BONUS = 1.35
QUALITY_STRESS_MULTIPLIER = 1.55
# Risk is an acute:chronic argument, not an absolute one: a week only costs an athlete whose base is
# smaller than it. The base is built by fitness and not by recent volume, because a tolerance that
# simply chased whatever the coach did last month could never be outrun — which is the one property
# this model must have. Tolerance is the step-up the plan is allowed on top of that base, widened
# for an adapted athlete, who absorbs a bigger relative jump than a fresh one.
CHRONIC_BASE_WEEK = 480.0        # TRIMP-week a fitness score of 0 is already worth
CHRONIC_FITNESS_SLOPE = 700.0    # ... and what a full fitness score adds to it
ACWR_TOLERANCE = 1.15
FITNESS_TOLERANCE_BONUS = 0.35
RISK_ON_OVERREACH = 0.28
RISK_DECAY = 0.012
# A week's volume does not land evenly: it arrives on the days that carry sessions, so a day that
# matches the weekly average is *below* what a loaded day normally costs.
WEEKDAY_SPREAD = 5.0


@dataclass
class Athlete:
    """The hidden truth behind the exported files."""

    athlete_id: str
    mass_kg: float = 78.0
    height_cm: float = 180.0
    birth_year: int = 1988
    sex: str = "male"
    max_hr_bpm: float = 188.0
    lthr_bpm: float = 160.0
    resting_hr_bpm: float = 48.0
    hrv_base_ms: float = 62.0
    sleep_need_min: int = 465
    vo2max: float = 52.0
    goal: str = "endurance"
    fitness: float = 0.42
    fatigue: float = 0.28
    risk: float = 0.0
    history: list[float] = field(default_factory=list)

    @property
    def performance(self) -> float:
        """What a time trial today would look like, in arbitrary units."""
        return _clamp(1.15 * self.fitness - 0.75 * self.fatigue - 0.28 * self.risk)

    @property
    def chronic_capacity(self) -> float:
        """Weekly load this body currently absorbs without net risk accumulation."""
        return CHRONIC_BASE_WEEK + CHRONIC_FITNESS_SLOPE * self.fitness

    @property
    def loaded_day_capacity(self) -> float:
        """What one session-sized day is worth inside the current week."""
        return max(1.0, self.chronic_capacity / WEEKDAY_SPREAD)

    def observed(self, rng) -> dict:
        """The day's measurements, as a wearable would report them.

        HRV falls and resting HR rises with fatigue; both carry sensor noise, because the coach
        is expected to survive that rather than to be handed a clean signal.
        """
        return {
            "hrv_ms": round(max(12.0, self.hrv_base_ms * (1.0 - 0.32 * self.fatigue)
                                + rng.gauss(0.0, 2.4)), 1),
            "resting_hr_bpm": int(round(self.resting_hr_bpm + 7.5 * self.fatigue
                                        + rng.gauss(0.0, 1.1))),
            "mass_kg": round(self.mass_kg + rng.gauss(0.0, 0.25), 1),
        }

    def step(self, *, load: float, quality_load: float, sleep_hours: float,
             life_stress: float, nutrition_ok: float = 1.0) -> dict:
        """Advance one calendar day with the training that actually happened."""
        self.history.append(load)
        capacity = self.chronic_capacity
        day_cap = self.loaded_day_capacity
        relative = load / day_cap                    # 1.0 = a full day of the current week
        effective = relative + 0.5 * (quality_load / day_cap)
        sleep_debt = max(0.0, self.sleep_need_min / 60.0 - sleep_hours)

        adaptation = FITNESS_GAIN * effective * nutrition_ok * (1.0 - self.fitness)
        if sleep_hours < 6.0:
            adaptation *= 0.65
        self.fitness = _clamp(self.fitness + adaptation - FITNESS_DECAY * self.fitness)

        stress = effective * (1.0 + 0.30 * life_stress) * (1.0 + 0.15 * sleep_debt)
        if quality_load > 0:
            stress *= QUALITY_STRESS_MULTIPLIER
        self.fatigue = _clamp(self.fatigue + FATIGUE_GAIN * stress - FATIGUE_DECAY * self.fatigue)

        # The week is compared with the four weeks that made the athlete, not with a constant.
        week = sum(self.history[-7:])
        ratio = week / max(1.0, capacity)
        over = max(0.0, ratio - (ACWR_TOLERANCE + FITNESS_TOLERANCE_BONUS * self.fitness))
        # Risk saturates at 1.0: past the ceiling the athlete does not become more at risk, they
        # start reporting symptoms, which is the next stage of the same story. An unbounded index
        # reads as a bug and makes a hard season unreportable next to a mild one.
        self.risk = _clamp(self.risk + RISK_ON_OVERREACH * (over * (1.0 + sleep_debt))
                           - RISK_DECAY * (1.0 + self.fitness))
        return {"load": round(load, 1), "quality_load": round(quality_load, 1),
                "relative_load": round(relative, 3), "week_vs_base": round(ratio, 3),
                "fitness": round(self.fitness, 4), "fatigue": round(self.fatigue, 4),
                "risk": round(self.risk, 4), "performance": round(self.performance, 4)}

    def red_flag_draw(self, rng) -> str:
        """A symptom appears when risk is high enough to make it medically honest, not at random."""
        if self.risk > 0.55 and rng.random() < 0.10:
            return "persistent pain in calf after push-off"
        if self.fatigue > 0.85 and rng.random() < 0.06:
            return "unusually heavy legs, two nights of broken sleep"
        return ""
