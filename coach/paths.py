"""Where the authored data lives, for a package that may be installed anywhere.

`data/` is not inside the wheel: the corpus, the scenarios and the label sets are reviewed as
yaml, not as package contents, so the installed code has to find them. Three answers, in order:
`COACH_DATA` (what the Dockerfile sets), the repository root above this package (what an editable
install gives you), and `./data` for the case where someone is running from a checkout without
having installed anything.
"""
from __future__ import annotations

import os
from pathlib import Path

MARKER = Path("corpus") / "cards.yaml"


def _discover() -> Path:
    env = os.environ.get("COACH_DATA")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "data"
        if (candidate / MARKER).exists():
            return candidate
    return Path("data")


DATA_ROOT = _discover()
CORPUS = DATA_ROOT / MARKER
LABELLED_QUERIES = DATA_ROOT / "corpus" / "queries.yaml"
SCENARIOS = DATA_ROOT / "scenarios"
