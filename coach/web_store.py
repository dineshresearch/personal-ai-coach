from __future__ import annotations

import hashlib
import json
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

from .store.db import Database
from .web_models import PublicTraceEvent, Settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS web_migrations(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS web_runs(
 id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, status TEXT NOT NULL,
 request TEXT NOT NULL, request_hash TEXT NOT NULL, idempotency_key TEXT UNIQUE NOT NULL,
 result TEXT, error TEXT, created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
 reserved_usd REAL NOT NULL DEFAULT 0, charged_usd REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS web_events(
 run_id TEXT NOT NULL REFERENCES web_runs(id) ON DELETE CASCADE,
 seq INTEGER NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(run_id,seq));
CREATE TABLE IF NOT EXISTS web_revisions(
 id TEXT PRIMARY KEY, run_id TEXT NOT NULL REFERENCES web_runs(id), date TEXT NOT NULL,
 version INTEGER NOT NULL, outcome TEXT NOT NULL, context_hash TEXT NOT NULL,
 snapshot TEXT NOT NULL, payload TEXT NOT NULL, decision TEXT NOT NULL,
 accept_key TEXT UNIQUE, created_at TEXT NOT NULL, UNIQUE(date,version));
CREATE TABLE IF NOT EXISTS web_feedback(
 id TEXT PRIMARY KEY, idempotency_key TEXT UNIQUE NOT NULL, payload TEXT NOT NULL,
 created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS web_imports(
 id TEXT PRIMARY KEY, payload TEXT NOT NULL, committed INTEGER NOT NULL DEFAULT 0,
 created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS web_provenance(
 record_id INTEGER PRIMARY KEY REFERENCES records(id) ON DELETE CASCADE,
 imported_at TEXT NOT NULL, source TEXT NOT NULL, timezone TEXT NOT NULL,
 schema_version INTEGER NOT NULL, units TEXT NOT NULL, quality_flags TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS web_runs_created ON web_runs(created_at);
CREATE INDEX IF NOT EXISTS web_revisions_date ON web_revisions(date);
"""

EVENT_FIELDS = {
    "run.started": {"provider", "cost_kind"},
    "route.selected": {"mode", "requested_mode", "reason", "task", "search", "candidates", "effort"},
    "stage.started": {"name"}, "stage.completed": {"name", "duration_ms", "cached"},
    "tool.started": {"tool"}, "tool.completed": {"tool", "hits", "duration_ms"},
    "tool.failed": {"tool", "reason"}, "search.query": {"query"},
    "source.discovered": {"id", "title", "url"}, "source.checked": {"id", "status"},
    "answer.delta": {"text"}, "answer.completed": {"characters"},
    "plan.draft": {"revision_id", "version", "outcome"},
    "validation.completed": {"blocks", "warnings", "raw_proposal_blocks", "repair_count", "abstained"},
    "budget.updated": {"spent_usd", "reserved_usd", "cap_usd", "cost_kind"},
    "run.retrying": {"attempt", "reason"}, "run.failed": {"reason"},
    "run.cancelled": {"reason"}, "run.completed": {"outcome", "duration_ms"},
}
TERMINAL = {"completed", "cancelled", "failed", "interrupted"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def identifier(prefix: str) -> str:
    return prefix + "_" + uuid.uuid4().hex


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


class WebStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.path = self.root / "coach.db"
        self.lock = threading.RLock()
        with self.connection() as db:
            db.conn.executescript(SCHEMA)
            db.conn.execute("INSERT OR IGNORE INTO web_migrations VALUES(1,?)", (now(),))
            db.conn.execute("INSERT OR IGNORE INTO web_migrations VALUES(2,?)", (now(),))
            db.conn.commit()
            rows = db.conn.execute("SELECT id,reserved_usd FROM web_runs WHERE status IN ('queued','running')").fetchall()
        for row in rows:
            self.finish(row["id"], "interrupted", error="Server restarted; retry to start a new run.", charged=row["reserved_usd"])
        self.prune()

    @contextmanager
    def connection(self):
        db = Database(self.path)
        try:
            yield db
        finally:
            db.close()

    def settings(self) -> Settings:
        with self.connection() as db:
            raw = db.meta_get("web_settings")
        return Settings.model_validate_json(raw) if raw else Settings()

    def save_settings(self, settings: Settings):
        with self.lock, self.connection() as db:
            db.meta_set("web_settings", settings.model_dump_json())

    def event(self, run_id: str, event: str, payload: dict | None = None,
              stage: str = "run", status: str = "running") -> dict | None:
        if event not in EVENT_FIELDS:
            raise ValueError("unknown public event")
        public = {k: v for k, v in (payload or {}).items() if k in EVENT_FIELDS[event]}
        with self.lock, self.connection() as db:
            row = db.conn.execute("SELECT conversation_id,status FROM web_runs WHERE id=?", (run_id,)).fetchone()
            if not row or row["status"] in TERMINAL:
                return None
            seq = db.conn.execute("SELECT COALESCE(MAX(seq),0)+1 FROM web_events WHERE run_id=?", (run_id,)).fetchone()[0]
            out = PublicTraceEvent(run_id=run_id, conversation_id=row["conversation_id"], seq=seq,
                                   event=event, timestamp=now(), span_id=f"{run_id}:{stage}",
                                   stage=stage, status=status, payload=public).model_dump(mode="json")
            db.conn.execute("INSERT INTO web_events VALUES(?,?,?)", (run_id, seq, canonical(out)))
            db.conn.commit()
            return out

    def finish(self, run_id: str, status: str, result=None, error=None, charged=0.0):
        with self.lock, self.connection() as db:
            row = db.conn.execute("SELECT status,conversation_id FROM web_runs WHERE id=?", (run_id,)).fetchone()
            if not row or row["status"] in TERMINAL:
                return
            event = "run.failed" if status == "interrupted" else "run." + status
            payload = {"reason": error} if error else {"outcome": (result or {}).get("outcome", "answer")}
            db.conn.execute("BEGIN IMMEDIATE")
            seq = db.conn.execute("SELECT COALESCE(MAX(seq),0)+1 FROM web_events WHERE run_id=?", (run_id,)).fetchone()[0]
            terminal = PublicTraceEvent(run_id=run_id, conversation_id=row["conversation_id"], seq=seq,
                                        event=event, timestamp=now(), span_id=f"{run_id}:run",
                                        status=status, payload=payload).model_dump(mode="json")
            db.conn.execute("INSERT INTO web_events VALUES(?,?,?)", (run_id, seq, canonical(terminal)))
            db.conn.execute("UPDATE web_runs SET status=?,result=?,error=?,updated_at=?,charged_usd=?,reserved_usd=0 WHERE id=?",
                            (status, canonical(result) if result is not None else None, error, now(), charged, run_id))
            if status in ("cancelled", "failed", "interrupted"):
                db.conn.execute("UPDATE web_revisions SET outcome='rejected' WHERE run_id=? AND outcome='draft'", (run_id,))
            db.conn.commit()

    def run(self, run_id: str) -> dict | None:
        with self.connection() as db:
            row = db.conn.execute("SELECT * FROM web_runs WHERE id=?", (run_id,)).fetchone()
        if not row:
            return None
        return {"id": row["id"], "conversation_id": row["conversation_id"], "status": row["status"],
                "request": json.loads(row["request"]), "result": json.loads(row["result"]) if row["result"] else None,
                "error": row["error"], "created_at": row["created_at"], "updated_at": row["updated_at"]}

    def events(self, run_id: str, after: int = 0) -> list[dict]:
        with self.connection() as db:
            rows = db.conn.execute("SELECT payload FROM web_events WHERE run_id=? AND seq>? ORDER BY seq LIMIT 256", (run_id, after)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def revisions(self, day: str | None = None) -> list[dict]:
        with self.connection() as db:
            sql = "SELECT payload,outcome FROM web_revisions"
            rows = db.conn.execute(sql + (" WHERE date=?" if day else "") + " ORDER BY created_at DESC LIMIT 100", (day,) if day else ()).fetchall()
        return [dict(json.loads(row["payload"]), outcome=row["outcome"]) for row in rows]

    def snapshot(self) -> Database:
        snapshot = Database(":memory:")
        with self.lock, self.connection() as db:
            db.conn.backup(snapshot.conn)
        return snapshot

    def prune(self):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=self.settings().retention_days)).isoformat()
        with self.lock, self.connection() as db:
            db.conn.execute("DELETE FROM web_imports WHERE created_at<?", (cutoff,))
            old = db.conn.execute("SELECT id FROM web_runs WHERE created_at<? AND status IN ('completed','failed','cancelled','interrupted') AND id NOT IN (SELECT run_id FROM web_revisions)", (cutoff,)).fetchall()
            db.conn.executemany("DELETE FROM web_runs WHERE id=?", [(r[0],) for r in old])
            db.conn.commit()

    def export(self) -> dict:
        with self.lock, self.connection() as db:
            tables = ("records", "decisions", "meta", "web_runs", "web_events", "web_revisions", "web_feedback", "web_provenance")
            data = {table: [dict(r) for r in db.conn.execute("SELECT * FROM " + table)] for table in tables}
        data["meta"] = [r for r in data["meta"] if r["key"] in ("profile", "web_settings")]
        return {"format": "coach-backup", "version": 2, "exported_at": now(), "tables": data}

    def delete_all(self):
        with self.lock, self.connection() as db:
            db.conn.execute("BEGIN IMMEDIATE")
            for table in ("web_provenance", "web_events", "web_revisions", "web_feedback", "web_imports", "web_runs", "cache", "decisions", "records", "meta"):
                db.conn.execute("DELETE FROM " + table)
            db.conn.commit()
            db.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            db.conn.execute("VACUUM")
        # Only server-owned artifacts are removed, never arbitrary paths supplied by a client.
        for name in ("traces", "plans", "features", "replay", "imports"):
            folder = self.root / name
            if folder.is_dir() and not folder.is_symlink():
                for path in folder.iterdir():
                    if path.is_file() and not path.is_symlink():
                        path.unlink()
