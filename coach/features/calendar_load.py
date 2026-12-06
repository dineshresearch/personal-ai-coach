"""Calendar-derived availability: committed time, free training slots, life-load score."""
from __future__ import annotations

from datetime import date, datetime, time, timedelta

from ..schema.context import CalendarWindow
from ..schema.records import CalendarEvent

DAY_START = time(5, 30)
DAY_END = time(22, 30)
MIN_SESSION_MIN = 30


def _mins(t: time) -> int:
    return t.hour * 60 + t.minute


def _t(mins: int) -> time:
    mins = max(0, min(24 * 60 - 1, int(mins)))
    return time(mins // 60, mins % 60)


def events_on(events: list[CalendarEvent], day: date) -> list[CalendarEvent]:
    out = []
    for e in events:
        if e.start.date() <= day <= e.end.date():
            out.append(e)
    return sorted(out, key=lambda e: e.start)


def free_slots(day_events: list[CalendarEvent]) -> list[tuple[time, time]]:
    """Gaps inside the waking window, long enough to train in."""
    busy = []
    for e in day_events:
        s = max(_mins(DAY_START), _mins(e.start.time()) if e.start.date() == e.end.date()
                else _mins(DAY_START))
        en = min(_mins(DAY_END), _mins(e.end.time()) if e.start.date() == e.end.date()
                 else _mins(DAY_END))
        if en > s:
            busy.append((s, en))
    busy.sort()
    gaps, cursor = [], _mins(DAY_START)
    for s, en in busy:
        if s - cursor >= MIN_SESSION_MIN:
            gaps.append((_t(cursor), _t(s)))
        cursor = max(cursor, en)
    if _mins(DAY_END) - cursor >= MIN_SESSION_MIN:
        gaps.append((_t(cursor), _t(_mins(DAY_END))))
    return gaps


def window_for(events: list[CalendarEvent], day: date, horizon_days: int = 1,
               include_future: bool = False) -> CalendarWindow:
    day_events = events_on(events, day)
    meeting = sum(
        (e.end - e.start).seconds / 60 for e in day_events if e.kind in ("work", "other")
    )
    committed = sum((e.end - e.start).seconds / 60 for e in day_events)
    commute = sum(e.commute_min for e in day_events)
    travel = any(e.kind == "travel" for e in day_events)
    ends = [e.end.time() for e in day_events if e.kind in ("work", "travel", "social")]
    late = max(ends) if ends and max(_mins(e) for e in ends) >= 20 * 60 else None
    deep = sum((e.end - e.start).seconds / 60 for e in day_events
               if e.kind == "work" and (e.end - e.start).seconds / 60 >= 90)
    slots = free_slots(day_events)
    max_session = max([_mins(b) - _mins(a) for a, b in slots], default=0)
    life = round(min(1.0, (meeting / 480.0) * 0.5 + (0.3 if travel else 0.0)
                     + (0.2 if late else 0.0) + (min(commute, 180) / 180.0) * 0.2), 3)
    w = CalendarWindow(
        date=day,
        events=day_events,
        horizon_days=horizon_days,
        committed_min=int(round(committed)),
        meeting_min=int(round(meeting)),
        deep_work_min=int(round(deep)),
        commute_min=int(commute),
        travel=travel,
        late_finish=late,
        free_slots=slots,
        max_session_min=min(240, max_session),
        life_load_score=life,
    )
    if include_future and horizon_days > 1:
        w.next_days = [
            window_for(events, day + timedelta(days=i), 1, False)
            for i in range(1, horizon_days)
        ]
    return w


def conflict(day_events: list[CalendarEvent], start: time, duration_min: int,
              buffer_min: int = 10) -> list[str]:
    """Titles of events the proposed session would collide with."""
    s = _mins(start) - buffer_min
    e = _mins(start) + duration_min + buffer_min
    out = []
    for ev in day_events:
        if ev.start.date() != ev.end.date():
            out.append(ev.title)
            continue
        a, b = _mins(ev.start.time()), _mins(ev.end.time())
        if max(s, a) < min(e, b):
            out.append(ev.title)
    return out


def earliest_feasible(w: CalendarWindow, duration_min: int) -> time | None:
    for start, end in w.free_slots:
        if _mins(end) - _mins(start) >= duration_min:
            return start
    return None


def fits_in_slot(slots: list[tuple[time, time]], start: time, duration_min: int) -> bool:
    """Whether a session beginning at `start` sits wholly inside one open window.

    A free slot is the complement of the committed time, so anything inside it is feasible by
    construction. The transition buffer is a second, stricter question, and applying it here would
    make the calendar refuse the very slots it publishes.
    """
    end = _mins(start) + duration_min
    return any(_mins(a) <= _mins(start) and end <= _mins(b) for a, b in slots)


def race_days_ahead(events: list[CalendarEvent], day: date, horizon_days: int = 84) -> int | None:
    """Days until the next race on the calendar, if one is inside the planning horizon.

    A race is the one hard date the coach cannot move, so the taper rules key off it. An event
    recorded as `other` with the word in its title still counts, because exports are messy.
    """
    best: int | None = None
    for e in events:
        if e.start.date() < day:
            continue
        if e.kind != "race" and "race" not in e.title.lower():
            continue
        gap = (e.start.date() - day).days
        if gap <= horizon_days and (best is None or gap < best):
            best = gap
    return best


def race_days_since(events: list[CalendarEvent], day: date, horizon_days: int = 7) -> int | None:
    """Days since the most recent race, if one is inside the recovery horizon.

    The forward taper is a plan; the day after a race is damage. A 10k raced hard and a Sunday
    4-hour trail day cost the same legs, and the calendar knows which one it is sitting next to.
    """
    best: int | None = None
    for e in events:
        d = e.start.date()
        if d >= day:
            continue
        if e.kind != "race" and "race" not in e.title.lower():
            continue
        gap = (day - d).days
        if gap <= horizon_days and (best is None or gap < best):
            best = gap
    return best
