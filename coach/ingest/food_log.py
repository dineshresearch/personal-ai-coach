"""Food-log CSV ingestion: date,slot,item,kcal,protein_g,carb_g,fat_g,alcohol_units."""
from __future__ import annotations

import csv
from datetime import date
from pathlib import Path
from typing import Iterator

from ..schema.records import MealLog
from .base import RawRecord, dump


def _num(row: dict, key: str) -> float | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


class FoodLogAdapter:
    name = "food_log"

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def load(self, since: date, until: date) -> Iterator[RawRecord]:
        with self.path.open(newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                try:
                    d = date.fromisoformat((row.get("date") or "").strip())
                except ValueError:
                    continue
                if not (since <= d <= until):
                    continue
                meal = MealLog(
                    date=d,
                    slot=(row.get("slot") or "snack").strip().lower(),
                    items=[(row.get("item") or "item").strip()],
                    kcal=_num(row, "kcal"), protein_g=_num(row, "protein_g"),
                    carb_g=_num(row, "carb_g"), fat_g=_num(row, "fat_g"),
                    alcohol_units=_num(row, "alcohol_units"),
                )
                yield ("meal", d, self.name, dump(meal))
