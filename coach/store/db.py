"""SQLite store: raw records, committed decisions, retrieval index, LLM response cache."""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Iterator

from ..schema.context import DecisionSummary
from ..schema.plan import Decision, Violation
from ..schema.records import (
    BodyMetrics,
    CalendarEvent,
    MealLog,
    Note,
    SleepSession,
    Workout,
)

MIGRATIONS = Path(__file__).with_name("migrations.sql")

MODELS = {
    "sleep": SleepSession,
    "workout": Workout,
    "calendar": CalendarEvent,
    "meal": MealLog,
    "body": BodyMetrics,
    "note": Note,
}


def _iso(d: date | datetime) -> str:
    return d.date().isoformat() if isinstance(d, datetime) else d.isoformat()


class Database:
    def __init__(self, path: str | Path = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self.migrate()

    def migrate(self) -> None:
        self.conn.executescript(MIGRATIONS.read_text(encoding="utf-8"))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    # ---------------- records ----------------
    def upsert_records(self, records: Iterable[tuple[str, date, str, dict]]) -> int:
        rows = [(kind, _iso(d), source, json.dumps(payload, sort_keys=True))
                for kind, d, source, payload in records]
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO records(kind, date, source, payload) VALUES (?,?,?,?)", rows
        )
        self.conn.commit()
        return self.conn.total_changes - before

    def iter_records(
        self, kind: str | None = None, since: date | None = None, until: date | None = None
    ) -> Iterator[tuple[str, date, str, dict]]:
        sql, args = "SELECT kind, date, source, payload FROM records", []
        conds, cargs = [], []
        if kind:
            conds.append("kind=?"); cargs.append(kind)
        if since:
            conds.append("date>=?"); cargs.append(_iso(since))
        if until:
            conds.append("date<=?"); cargs.append(_iso(until))
        if conds:
            sql += " WHERE " + " AND ".join(conds)
        sql += " ORDER BY date, id"
        for row in self.conn.execute(sql, cargs):
            yield row["kind"], date.fromisoformat(row["date"]), row["source"], json.loads(row["payload"])

    def typed_records(self, kind: str, since: date | None = None, until: date | None = None) -> list:
        model = MODELS[kind]
        from zoneinfo import ZoneInfo
        profile = self.meta_get("profile")
        zone = ZoneInfo(json.loads(profile).get("timezone", "Europe/London")) if profile else ZoneInfo("Europe/London")
        records = []
        for k, d, s, p in self.iter_records(kind, since, until):
            record = model.model_validate(p)
            for name in ("start", "end", "bedtime", "waketime"):
                stamp = getattr(record, name, None)
                if isinstance(stamp, datetime) and stamp.tzinfo is not None:
                    setattr(record, name, stamp.astimezone(zone).replace(tzinfo=None))
            records.append(record)
        return records

    def count(self, kind: str | None = None) -> int:
        if kind is None:
            return self.conn.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        return self.conn.execute("SELECT COUNT(*) FROM records WHERE kind=?", (kind,)).fetchone()[0]

    def table_hashes(self) -> dict[str, str]:
        """Content hashes used to prove deterministic ingestion."""
        out = {}
        for kind in MODELS:
            h = hashlib.sha256()
            for k, d, s, p in self.iter_records(kind):
                h.update(f"{d}|{s}|{json.dumps(p, sort_keys=True)}\n".encode())
            out[kind] = h.hexdigest()[:16]
        return out

    # ---------------- decisions ----------------
    def save_decision(self, d: Decision, *, commit: bool = True) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO decisions
               (date, trace_id, arm, model, cost_usd, tokens_in, tokens_out, latency_ms,
                violations, payload)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                _iso(d.date), d.trace_id, d.arm, d.model, d.cost_usd, d.tokens_in,
                d.tokens_out, d.latency_ms,
                json.dumps([v.model_dump() for v in d.violations], sort_keys=True),
                d.model_dump_json(),
            ),
        )
        if commit:
            self.conn.commit()

    def load_decision(self, day: date, arm: str = "full") -> Decision | None:
        row = self.conn.execute(
            "SELECT payload FROM decisions WHERE date=? AND arm=?", (_iso(day), arm)
        ).fetchone()
        return Decision.model_validate_json(row["payload"]) if row else None

    def decisions_between(self, since: date, until: date, arm: str = "full") -> list[Decision]:
        rows = self.conn.execute(
            "SELECT payload FROM decisions WHERE date>=? AND date<=? AND arm=? ORDER BY date",
            (_iso(since), _iso(until), arm),
        ).fetchall()
        return [Decision.model_validate_json(r["payload"]) for r in rows]

    def recent_summaries(self, before: date, n: int = 14, arm: str = "full") -> list[DecisionSummary]:
        rows = self.conn.execute(
            "SELECT date, payload FROM decisions WHERE date<? AND arm=? ORDER BY date DESC LIMIT ?",
            (_iso(before), arm, n),
        ).fetchall()
        out = []
        for r in rows:
            d = Decision.model_validate_json(r["payload"])
            t = d.plan.training
            out.append(
                DecisionSummary(
                    date=d.date,
                    intent=d.plan.intent,
                    session=(t.type if t else "rest"),
                    duration_min=(t.duration_min if t else 0),
                    # Committed load is not stored on the decision; the simulation supplies it.
                    load=None,
                    rationale_excerpt=d.plan.rationale[:160],
                )
            )
        if self.conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='web_feedback'").fetchone():
            feedback = {}
            for row in self.conn.execute("SELECT payload FROM web_feedback ORDER BY created_at"):
                item = json.loads(row[0])
                if item["date"] < str(before):
                    feedback[item["date"]] = item
            for summary in out:
                item = feedback.get(str(summary.date))
                if item:
                    summary.adherence = {"followed": 1.0, "partial": 0.5, "skipped": 0.0}[item["adherence"]]
                    summary.response = "Self-report: " + item["adherence"]
                    if item.get("perceived_effort") is not None:
                        summary.response += f"; perceived effort {item['perceived_effort']}/10"
        return list(reversed(out))

    def decision_dates(self, arm: str = "full") -> list[date]:
        rows = self.conn.execute(
            "SELECT DISTINCT date FROM decisions WHERE arm=? ORDER BY date", (arm,)
        ).fetchall()
        return [date.fromisoformat(r["date"]) for r in rows]

    # ---------------- cards / index ----------------
    def replace_cards(self, cards: Iterable) -> int:
        self.conn.execute("DELETE FROM cards")
        self.conn.execute("DELETE FROM cards_fts")
        n = 0
        for c in cards:
            self.conn.execute(
                "INSERT INTO cards(id, modality, title, body, when_txt, never_txt, tags) "
                "VALUES (?,?,?,?,?,?,?)",
                (c.id, c.modality, c.title, c.body, " ".join(c.when), " ".join(c.never),
                 json.dumps(c.tags, sort_keys=True)),
            )
            self.conn.execute(
                "INSERT INTO cards_fts(id, title, body, when_txt, never_txt, tags) VALUES (?,?,?,?,?,?)",
                (c.id, c.title, c.body, " ".join(c.when), " ".join(c.never),
                 json.dumps(c.tags, sort_keys=True)),
            )
            n += 1
        self.conn.commit()
        return n

    def all_cards(self) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM cards ORDER BY id").fetchall()
        return [dict(r) for r in rows]

    def fts_search(self, query: str, limit: int = 40,
                   weights: tuple[float, ...] | None = None) -> list[tuple[str, float]]:
        """bm25() is lower-is-better; callers get a positive score back.

        SQLite only accepts *literal* numbers inside bm25(), so weights are formatted into the
        SQL after being coerced to floats — never interpolated from user text.
        """
        if weights is not None:
            cols = [r[1] for r in self.conn.execute("PRAGMA table_info(cards_fts)")]
            if len(weights) != len(cols):
                raise ValueError(f"bm25 needs one weight per column ({len(cols)}), got {len(weights)}")
            literal = ",".join(f"{float(w):g}" for w in weights)
            sql = f"SELECT id, bm25(cards_fts,{literal}) AS score FROM cards_fts WHERE cards_fts MATCH ? ORDER BY score LIMIT ?"
        else:
            sql = ("SELECT id, bm25(cards_fts) AS score FROM cards_fts WHERE cards_fts MATCH ? "
                   "ORDER BY score LIMIT ?")
        rows = self.conn.execute(sql, (query, limit)).fetchall()
        return [(r["id"], -r["score"]) for r in rows]

    def put_vectors(self, items: Iterable[tuple[str, list[float]]]) -> int:
        n = 0
        for cid, vec in items:
            blob = sqlite3.Binary(
                __import__("array").array("f", vec).tobytes()
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO vectors(id, dim, vec) VALUES (?,?,?)",
                (cid, len(vec), blob),
            )
            n += 1
        self.conn.commit()
        return n

    def all_vectors(self) -> dict[str, list[float]]:
        import array

        out = {}
        for r in self.conn.execute("SELECT id, vec FROM vectors"):
            a = array.array("f")
            a.frombytes(bytes(r["vec"]))
            out[r["id"]] = list(a)
        return out

    # ---------------- cache ----------------
    def cache_get(self, key: str) -> dict | None:
        row = self.conn.execute("SELECT payload FROM cache WHERE key=?", (key,)).fetchone()
        return json.loads(row["payload"]) if row else None

    def cache_put(self, key: str, stage: str, payload: dict, tokens_in: int = 0,
                  tokens_out: int = 0, cost_usd: float = 0.0) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO cache(key, stage, payload, tokens_in, tokens_out, cost_usd) "
            "VALUES (?,?,?,?,?,?)",
            (key, stage, json.dumps(payload, sort_keys=True), tokens_in, tokens_out, cost_usd),
        )
        self.conn.commit()

    def cache_size(self) -> int:
        return self.conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]

    def cache_hits(self) -> int:
        return int(self.meta_get("cache_hits", "0"))

    def bump_cache_hits(self) -> None:
        self.meta_set("cache_hits", str(self.cache_hits() + 1))

    def meta_get(self, key: str, default: str | None = None) -> str | None:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def meta_set(self, key: str, value: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?,?)", (key, str(value))
        )
        self.conn.commit()
