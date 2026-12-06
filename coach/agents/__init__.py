"""Scoped sub-agents. They share a blackboard (DayContext) and a toolbox namespace, not a chat."""
from __future__ import annotations

from .appraisal import AppraisalResult, deterministic as deterministic_appraisal
from .appraisal import expected_severity, propose as propose_appraisal
from .drafts import (AppraisalDraft, CoachNote, NutritionDraft, RecoveryDraft, SessionOption,
                     TrainingDraft)
from .nutrition import propose as propose_nutrition, to_target as nutrition_target
from .prompts import state_view
from .recovery import filter_escalation, propose as propose_recovery
from .simulated import default_policies, simulated_coach
from .training import propose as propose_training

__all__ = [
    "AppraisalDraft", "AppraisalResult", "CoachNote", "NutritionDraft", "RecoveryDraft",
    "SessionOption", "TrainingDraft",
    "default_policies", "deterministic_appraisal", "expected_severity", "filter_escalation",
    "nutrition_target", "propose_appraisal", "propose_nutrition", "propose_recovery",
    "propose_training", "simulated_coach", "state_view",
]
