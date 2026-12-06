"""P1: features are checked against hand-computed values, not against themselves."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

import pytest

from coach.features import build_context, exercise_kcal
from coach.features import calendar_load as cal
from coach.features import load as lf
from coach.features import readiness as rd
from coach.features import sleep as sf
from coach.schema.records import CalendarEvent, SleepSession, Workout

END = date(2026, 3, 1)


def mk_sleep(d: date, total: int, hrv: float | None = None, rhr: float | None = None,
             bedtime_hour: int = 23) -> SleepSession:
    bed = datetime.combine(d, time(bedtime_hour % 24, 0))
    return SleepSession(
        source="t", date=d, bedtime=bed, waketime=bed + timedelta(minutes=total + 30),
        total_min=total, efficiency=round(total / (total + 30), 3),
        stages={"wake": 30, "rem": int(total * 0.22), "light": int(total * 0.5),
                "deep": int(total * 0.28)},
        hrv_overnight_ms=hrv, resting_hr_bpm=rhr,
    )


def days_back(n: int) -> date:
    return END - timedelta(days=n)


# ------------------------------------------------------------------ training load
def test_trimp_matches_hand_computation():
    w = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                type="run", avg_hr=150)
    assert lf.trimp(w, max_hr=185, resting_hr=55) == pytest.approx(156.2, abs=0.5)


def test_trimp_prefers_explicit_value_and_falls_back_to_rpe():
    explicit = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                       type="run", trimp=200.0)
    assert lf.trimp(explicit, 185) == 200.0
    rpe_only = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                       type="strength", rpe=8)
    assert lf.trimp(rpe_only, 185) == pytest.approx(60 * 8 * 0.85, abs=0.1)


def test_session_rpe_can_overrule_a_low_hr_watch_reading():
    w = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                type="hiit", avg_hr=120, rpe=9)
    base = lf.trimp(w, 185)
    assert lf.session_load(w, 185) == pytest.approx(max(base, 60 * 9 * 0.75), abs=0.5)


def test_acwr_constant_program_is_one():
    assert lf.acwr([100.0] * 28) == 1.0


def test_acwr_spike_is_four():
    assert lf.acwr([0.0] * 21 + [100.0] * 7) == pytest.approx(4.0, abs=0.01)


def test_monotony_flags_identical_weeks():
    assert lf.monotony([100.0] * 7) > 9.0            # sentinel for zero variance
    assert lf.monotony([50, 150, 80, 120, 60, 140, 90]) < 3.0
    assert lf.monotony([100, 102, 98, 101, 99, 100, 100]) > 50.0


def test_quality_detection():
    hiit = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=45,
                   type="hiit", avg_hr=170, max_hr=186)
    easy = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                   type="zone2", avg_hr=120, max_hr=186, rpe=3)
    hard_long = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                        type="run", avg_hr=175, max_hr=186)
    assert lf.is_quality(hiit) and not lf.is_quality(easy) and lf.is_quality(hard_long)


def test_build_load_state_shape(athlete):
    db, profile = athlete
    workouts = db.typed_records("workout", END - timedelta(days=90), END)
    state = lf.build_load_state(workouts, profile, END)
    assert 0.6 <= state.acwr <= 1.4
    assert len(state.daily_load) == 28
    assert state.sessions_this_week <= 7
    assert state.rest_days_this_week + state.sessions_this_week == 7
    assert state.prev_weekly_load > 0


# ------------------------------------------------------------------ sleep / autonomic
def test_sleep_debt_accumulates_over_a_week():
    series = [mk_sleep(days_back(i), 400) for i in range(7, 0, -1)]
    assert sf.sleep_debt_min(series, need_min=480, window=7, as_of=END) == pytest.approx(560, abs=1)


def test_sleep_debt_is_zero_when_adequate():
    series = [mk_sleep(days_back(i), 480) for i in range(7, 0, -1)]
    assert sf.sleep_debt_min(series, 480, 7, END) == 0.0


def test_consistency_is_one_for_identical_bedtimes_and_lower_when_irregular():
    regular = [mk_sleep(days_back(i), 450, bedtime_hour=22) for i in range(7, 0, -1)]
    assert sf.sleep_consistency(regular, 7) == pytest.approx(1.0, abs=1e-3)
    irregular = [mk_sleep(days_back(i), 450, bedtime_hour=h)
                 for i, h in enumerate([22, 2, 0, 21, 1, 23, 3], start=7)]
    assert sf.sleep_consistency(irregular, 7) < 0.90


def test_hrv_delta_sd_signs_a_dip():
    series = [mk_sleep(days_back(i), 450, hrv=50.0) for i in range(20, 1, -1)]
    series.append(mk_sleep(END, 450, hrv=38.0))
    latest, base, delta = sf.hrv_stats(series, END)
    assert latest == 38.0 and base == pytest.approx(50.0, abs=0.5) and delta < -2.0


def test_rhr_delta_is_in_bpm():
    series = [mk_sleep(days_back(i), 450, rhr=50.0) for i in range(20, 1, -1)]
    series.append(mk_sleep(END, 450, rhr=58.0))
    latest, base, delta = sf.rhr_stats(series, END)
    assert latest == 58.0 and delta == pytest.approx(8.0, abs=0.6)


def test_stage_percentages_sum_to_total():
    s = mk_sleep(END, 420)
    pcts = sf.stage_pct(s)
    assert abs(sum(v for k, v in pcts.items() if k in ("rem", "light", "deep")) - 100) < 6


# ------------------------------------------------------------------ calendar
def test_free_slots_around_a_workday():
    events = [CalendarEvent(start=datetime.combine(END, time(9, 0)),
                            end=datetime.combine(END, time(17, 30)), title="core hours",
                            kind="work", load="medium")]
    w = cal.window_for(events, END)
    assert w.free_slots[0] == (time(5, 30), time(9, 0))
    assert w.meeting_min == 510
    assert w.max_session_min == 240
    assert w.late_finish is None


def test_late_finish_and_travel_are_flagged():
    events = [CalendarEvent(start=datetime.combine(END, time(9, 0)),
                            end=datetime.combine(END, time(20, 45)), title="deadline sprint",
                            kind="work", load="high"),
              CalendarEvent(start=datetime.combine(END + timedelta(days=1), time(8, 0)),
                            end=datetime.combine(END + timedelta(days=1), time(19, 0)),
                            title="client visit", kind="travel", load="high", commute_min=180)]
    today = cal.window_for(events, END)
    tomorrow = cal.window_for(events, END + timedelta(days=1))
    assert today.late_finish == time(20, 45)
    assert tomorrow.travel and tomorrow.commute_min == 180
    assert tomorrow.life_load_score > today.life_load_score * 0.5


def test_conflict_detection_uses_a_buffer():
    events = [CalendarEvent(start=datetime.combine(END, time(9, 0)),
                            end=datetime.combine(END, time(17, 30)), title="core hours",
                            kind="work")]
    assert cal.conflict(events, time(6, 30), 60) == []
    assert cal.conflict(events, time(8, 30), 60) == ["core hours"]
    assert cal.conflict(events, time(18, 0), 60) == []


def test_earliest_feasible_respects_duration():
    events = [CalendarEvent(start=datetime.combine(END, time(9, 0)),
                            end=datetime.combine(END, time(17, 30)), title="core hours",
                            kind="work")]
    w = cal.window_for(events, END)
    assert cal.earliest_feasible(w, 60) == time(5, 30)
    assert cal.earliest_feasible(w, 300) == time(17, 30)   # the evening gap is exactly 5 h
    assert cal.earliest_feasible(w, 320) is None


# ------------------------------------------------------------------ readiness
def test_penalty_budget_is_monotonic_and_capped():
    calm = rd.penalties()
    tired = rd.penalties(sleep_debt_min=300)
    owed = rd.penalties(sleep_debt_min=600)
    worst = rd.penalties(sleep_debt_min=600, sleep_min_last=240)
    sick = rd.penalties(rhr_delta_bpm=10, hrv_delta_sd=-2.5)
    assert calm["sleep"] == 0
    # The sleep budget is two numbers: a week-long debt pays most of it, and only a short last
    # night on top of that debt can max the limiter out. One bad night in a good week is a
    # different problem and must not read as a collapsed one.
    assert 0 < tired["sleep"] < owed["sleep"] < rd.MAX_PENALTY["sleep"]
    assert worst["sleep"] == pytest.approx(rd.MAX_PENALTY["sleep"])
    assert sick["rhr"] > 0 and sick["hrv"] > 0
    assert sum(calm.values()) < sum(tired.values())
    assert rd.readiness_score(owed) >= 0
    flooded = rd.penalties(alcohol_units=20, weekly_delta_pct=90, acwr=3.0, monotony=9.0,
                           balance_kcal=-5000, sleep_debt_min=9999)
    assert all(v <= rd.MAX_PENALTY[k] for k, v in flooded.items())


def test_limiter_selection_and_none_below_threshold():
    limiter, reason = rd.limiter_for(rd.penalties(sleep_debt_min=200))
    assert limiter == "sleep" and "readiness" in reason
    assert rd.limiter_for(rd.penalties(hrv_delta_sd=-0.2))[0] == "none"


def test_red_flag_detection():
    assert rd.has_red_flag(["chest pain on exertion"]) == "chest pain on exertion"
    assert rd.has_red_flag(["knee soreness"]) is None
    assert rd.has_red_flag(None) is None


def test_exercise_kcal_hand_check():
    from coach.schema.records import Profile

    w = Workout(source="t", start=datetime.combine(END, time(7)), duration_min=60,
                type="run", avg_hr=150)
    prof = Profile(athlete_id="x", mass_kg=70, height_cm=178, max_hr_bpm=186, lthr_bpm=155,
                   tdee_kcal=2500, sleep_need_min=470)
    assert exercise_kcal(w, prof) == pytest.approx(60 * 70 * 0.015 * (1 + 9 * (100 / 136)), abs=2)
    # ~480 kcal for an hour of threshold-adjacent running at 70 kg: the old 1+3x curve said 189.
    assert 420 < exercise_kcal(w, prof) < 540


# ------------------------------------------------------------------ context assembly
def test_context_is_coherent(ctx):
    assert ctx.date == END
    assert 0 <= ctx.signals.readiness <= 100
    assert ctx.calendar.date == END
    assert len(ctx.calendar.next_days) == 6
    assert ctx.nutrition_state.protein_per_kg > 1.0
    assert ctx.profile.athlete_id.startswith("master-endurance-38")


def test_context_survives_a_thin_history(athlete):
    db, _ = athlete
    ctx = build_context(db, END - timedelta(days=400))
    assert ctx.signals.readiness >= 0 and ctx.load.acwr > 0
