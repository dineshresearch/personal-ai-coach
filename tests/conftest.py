from __future__ import annotations

from datetime import date

import pytest

from coach.features import build_context
from coach.ingest import SyntheticAdapter, ingest_all, profile_to_db
from coach.store.db import Database

END = date(2026, 3, 1)


def make_db(persona="master-endurance-38", seed=7, weeks=12, inject=None, end=END,
            extra_events=None, profile_overrides=None) -> tuple[Database, object]:
    db = Database(":memory:")
    adapter = SyntheticAdapter(seed=seed, weeks=weeks, persona=persona, end=end,
                               inject=inject, extra_events=extra_events,
                               profile_overrides=profile_overrides)
    ingest_all(db, [adapter], date(2024, 1, 1), end)
    profile_to_db(db, adapter.profile)
    return db, adapter.profile


@pytest.fixture(scope="session")
def athlete():
    return make_db()


@pytest.fixture
def ctx(athlete):
    db, _ = athlete
    return build_context(db, END)
