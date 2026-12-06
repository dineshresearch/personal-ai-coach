"""Cost guard. A decision that would exceed the budget stops before it is bought."""
from __future__ import annotations

from typing import Optional
import math


class BudgetExceeded(RuntimeError):
    def __init__(self, spent: float, cap: float, stage: str = ""):
        self.spent, self.cap, self.stage = spent, cap, stage
        super().__init__(f"budget exhausted: ${spent:.6f} >= ${cap:.6f} at stage {stage or '-'}")


class Budget:
    """Cumulative spend for a run, with a warning line and a hard cap.

    `hard=False` lets a run keep going over the cap while still reporting it, which is what you
    want in a long simulation: the number is the finding, not an exception.
    """

    def __init__(self, max_usd: float = 0.05, warn_at: float = 0.8, hard: bool = True,
                 label: str = "run"):
        if not math.isfinite(max_usd) or max_usd <= 0:
            raise ValueError("max_usd must be positive")
        if not 0 < warn_at <= 1:
            raise ValueError("warn_at is a fraction of max_usd in (0, 1]")
        self.max_usd = float(max_usd)
        self.warn_at = float(warn_at)
        self.hard = hard
        self.label = label
        self.spent = 0.0
        self.calls = 0
        self.stages: dict[str, float] = {}
        self.over_cap = False
        self.blocked = 0.0

    @property
    def remaining(self) -> float:
        return max(0.0, self.max_usd - self.spent)

    @property
    def fraction(self) -> float:
        return self.spent / self.max_usd

    @property
    def exceeded(self) -> bool:
        """True once spend is at the cap, or once a call was refused for trying to pass it.

        A refused add leaves `spent` below the cap, but the run has hit its limit: every later
        call in the same shape would be refused too, so the guard must say so.
        """
        return self.blocked > 0 or self.spent >= self.max_usd

    def add(self, cost_usd: float, stage: str = "") -> float:
        if not math.isfinite(cost_usd) or cost_usd < 0:
            raise ValueError("cost cannot be negative")
        if self.hard and self.spent + cost_usd > self.max_usd:
            self.blocked = cost_usd
            self.over_cap = True
            raise BudgetExceeded(self.spent + cost_usd, self.max_usd, stage)
        self.spent += cost_usd
        self.calls += 1
        self.stages[stage or "-"] = round(self.stages.get(stage or "-", 0.0) + cost_usd, 6)
        if self.exceeded:
            self.over_cap = True
        return self.spent

    def would_exceed(self, cost_usd: float) -> bool:
        return self.spent + cost_usd > self.max_usd

    @property
    def warned(self) -> bool:
        """True once spend has crossed the warning line but is still inside the cap."""
        return self.fraction >= self.warn_at and not self.exceeded

    def snapshot(self) -> dict:
        return {
            "label": self.label,
            "spent_usd": round(self.spent, 6),
            "cap_usd": self.max_usd,
            "remaining_usd": round(self.remaining, 6),
            "fraction": round(self.fraction, 3),
            "calls": self.calls,
            "hard": self.hard,
            "warned": self.warned,
            "over_cap": self.over_cap,
            "blocked_usd": round(self.blocked, 6),
            "by_stage": dict(sorted(self.stages.items())),
        }

    def per_call_usd(self) -> Optional[float]:
        return round(self.spent / self.calls, 6) if self.calls else None
