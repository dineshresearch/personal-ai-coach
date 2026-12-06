from __future__ import annotations

import json
import tempfile
from datetime import date, datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import yaml

from .ingest import SyntheticAdapter, ingest_all, profile_from_db, profile_to_db
from .schema.records import Profile
from .store.db import MODELS
from .web_models import ImportRequest
from .web_store import canonical, digest, identifier, now


def normalize_timestamp(value: str, zone: ZoneInfo) -> str:
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        a, b = dt.replace(tzinfo=zone, fold=0), dt.replace(tzinfo=zone, fold=1)
        if a.utcoffset() != b.utcoffset():
            raise ValueError("Ambiguous or nonexistent local time: include an explicit UTC offset")
        if a.astimezone(timezone.utc).astimezone(zone).replace(tzinfo=None) != dt:
            raise ValueError("Nonexistent local time")
        dt = a
    return dt.astimezone(zone).isoformat()


def record_key(kind, payload):
    fields = {k: v for k, v in payload.items() if k != "source"}
    return digest((kind, fields))


def normalized_rows(rows, tz: str):
    zone = ZoneInfo(tz)
    output, seen, duplicates = [], set(), 0
    for kind, day, source, payload in rows:
        model = MODELS[kind]
        payload = dict(payload)
        for field in ("start", "end", "bedtime", "waketime"):
            if field in payload:
                payload[field] = normalize_timestamp(payload[field], zone)
        record = model.model_validate(payload)
        if kind == "calendar" and record.end <= record.start:
            raise ValueError("Calendar end must be after start")
        if kind == "sleep" and record.waketime <= record.bedtime:
            raise ValueError("Wake time must be after bedtime")
        payload = record.model_dump(mode="json")
        event_day = payload.get("date") or payload["start"][:10]
        key = record_key(kind, payload)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        output.append([kind, event_day, source, payload])
    return output, duplicates


def preview_import(store, request: ImportRequest) -> dict:
    ZoneInfo(request.timezone)
    content = request.content
    profile = None
    warnings = []
    if request.format == "backup":
        return preview_backup(store, content)
    if request.format == "profile":
        try:
            obj = json.loads(content) if content.lstrip().startswith("{") else yaml.safe_load(content)
        except yaml.YAMLError as exc:
            raise ValueError("Invalid profile document") from exc
        profile = Profile.model_validate(obj).model_dump(mode="json")
        ZoneInfo(profile["timezone"])
        rows = []
    elif request.format == "jsonl":
        rows = []
        for index, line in enumerate(content.splitlines(), 1):
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            obj = json.loads(line)
            kind = obj.pop("kind", "")
            if kind not in MODELS:
                raise ValueError(f"Unknown record type on line {index}")
            rec = MODELS[kind].model_validate(obj)
            payload = rec.model_dump(mode="json")
            day = payload.get("date") or payload["start"][:10]
            rows.append([kind, day, str(payload.get("source", "jsonl")), payload])
    else:
        from .cli import _adapter_for
        if request.format == "apple" and ("<!DOCTYPE" in content.upper() or "<!ENTITY" in content.upper() or "\x00" in content):
            raise ValueError("XML entities and document declarations are disabled")
        root = store.root / "imports"
        root.mkdir(exist_ok=True, mode=0o700)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", suffix=".txt", dir=root, delete=False) as fh:
            fh.write(content)
            filename = Path(fh.name)
        try:
            rows = list(_adapter_for(request.format, str(filename)).load(date(1900, 1, 1), date(2100, 1, 1)))
        finally:
            filename.unlink(missing_ok=True)
        warnings.append("Review record counts: unsupported fields are not imported by this adapter.")
    rows, duplicates = normalized_rows(rows, request.timezone)
    with store.connection() as db:
        base_hash = digest(db.table_hashes())
        existing_rows = list(db.iter_records())
        existing = {record_key(k, p) for k, _, _, p in existing_rows}
    accepted = [r for r in rows if record_key(r[0], r[3]) not in existing]
    spans = []
    from datetime import timedelta
    for kind, _, source, payload in [*existing_rows, *accepted]:
        if kind not in ("sleep", "workout"):
            continue
        a = datetime.fromisoformat(normalize_timestamp(payload.get("bedtime", payload.get("start")), ZoneInfo(request.timezone))).astimezone(timezone.utc)
        b = datetime.fromisoformat(normalize_timestamp(payload["waketime"], ZoneInfo(request.timezone))).astimezone(timezone.utc) if kind == "sleep" else a + timedelta(minutes=payload["duration_min"])
        if any(k == kind and s != source and a < end and b > start for k, s, start, end in spans):
            raise ValueError("Conflicting overlapping device records; import one authoritative source")
        spans.append((kind, source, a, b))
    duplicates += len(rows) - len(accepted)
    if not accepted and profile is None and not duplicates:
        raise ValueError("No supported records found")
    preview_id = identifier("import")
    body = {"preview_id": preview_id, "records": len(accepted), "duplicates": duplicates,
            "counts": {k: sum(r[0] == k for r in accepted) for k in MODELS},
            "profile": profile is not None, "warnings": warnings,
            "first_date": min((r[1] for r in accepted), default=None),
            "last_date": max((r[1] for r in accepted), default=None),
            "timezone": request.timezone, "committed": False}
    private = {"summary": body, "rows": accepted, "profile": profile, "base_hash": base_hash}
    with store.lock, store.connection() as db:
        db.conn.execute("INSERT INTO web_imports VALUES(?,?,0,?)", (preview_id, canonical(private), now()))
        db.conn.commit()
    return body


def commit_import(store, preview_id: str) -> dict:
    with store.lock, store.connection() as db:
        row = db.conn.execute("SELECT * FROM web_imports WHERE id=?", (preview_id,)).fetchone()
        if not row:
            raise ValueError("Import preview not found or expired")
        data = json.loads(row["payload"])
        if row["committed"]:
            return dict(data["summary"], committed=True)
        if "backup" in data:
            return restore_backup(store, db, preview_id, data)
        db.conn.execute("BEGIN IMMEDIATE")
        if digest(db.table_hashes()) != data["base_hash"]:
            raise ValueError("Data changed since preview; validate the import again")
        for kind, day, source, payload in data["rows"]:
            stored = json.dumps(payload, sort_keys=True)
            inserted = db.conn.execute("INSERT OR IGNORE INTO records(kind,date,source,payload) VALUES(?,?,?,?)",
                                       (kind, day, source, stored))
            if inserted.rowcount:
                units = {k: "minutes" if k.endswith("_min") else "grams" if k.endswith("_g") else "kilograms" if k.endswith("_kg") else "milliseconds" if k.endswith("_ms") else "beats/minute" if k.endswith("_bpm") or k in ("avg_hr", "max_hr") else "kilocalories" if k == "kcal" else "kilometres" if k.endswith("_km") else "TRIMP" if k == "trimp" else "dimensionless" for k, v in payload.items() if isinstance(v, (int, float))}
                db.conn.execute("INSERT INTO web_provenance VALUES(?,?,?,?,?,?,?)",
                                (inserted.lastrowid, now(), source, data["summary"]["timezone"], 1, canonical(units), canonical(["user_import", "not_independently_verified"])))
        if data["profile"]:
            db.conn.execute("INSERT OR REPLACE INTO meta VALUES('profile',?)", (canonical(data["profile"]),))
        db.conn.execute("INSERT OR REPLACE INTO meta VALUES('data_origin','imported')")
        db.conn.execute("UPDATE web_imports SET committed=1 WHERE id=?", (preview_id,))
        db.conn.commit()
        return dict(data["summary"], committed=True)


def preview_backup(store, content: str) -> dict:
    backup = json.loads(content)
    if backup.get("format") != "coach-backup" or backup.get("version") != 2:
        raise ValueError("Unsupported backup format/version")
    tables = backup.get("tables", {})
    allowed = {"records", "decisions", "meta", "web_runs", "web_events", "web_revisions", "web_feedback", "web_provenance"}
    if set(tables) != allowed or any(not isinstance(rows, list) for rows in tables.values()):
        raise ValueError("Invalid backup tables")
    with store.connection() as db:
        for name, rows in tables.items():
            columns = {r[1] for r in db.conn.execute("PRAGMA table_info(" + name + ")")}
            for row in rows:
                if set(row) != columns:
                    raise ValueError("Invalid backup columns")
    from .store.db import Database
    from .schema.plan import Decision
    from .features import build_context
    from .rules import validate
    temp = Database(":memory:")
    try:
        for row in tables["meta"]:
            if row["key"] == "profile":
                profile_to_db(temp, Profile.model_validate_json(row["value"]))
        for row in tables["records"]:
            if row["kind"] not in MODELS:
                raise ValueError("Unknown record in backup")
            payload = MODELS[row["kind"]].model_validate_json(row["payload"]).model_dump(mode="json")
            temp.upsert_records([(row["kind"], date.fromisoformat(row["date"]), row["source"], payload)])
        from .web_models import RunRequest, PublicTraceEvent, PlanRevision, FeedbackRecord
        decisions = {}
        for row in tables["decisions"]:
            decision = Decision.model_validate_json(row["payload"])
            if row["date"] != str(decision.date) or row["arm"] != decision.arm:
                raise ValueError("Backup decision identity mismatch")
            verdict = validate(build_context(temp, decision.date), decision.plan)
            if any(v.severity == "block" for v in verdict):
                raise ValueError("Backup contains a decision blocked by current rules")
            decisions[(row["date"], row["arm"])] = decision
        runs = {r["id"] for r in tables["web_runs"]}
        for row in tables["web_runs"]:
            RunRequest.model_validate_json(row["request"])
            if row["status"] not in {"queued", "running", "completed", "cancelled", "failed", "interrupted"} or not 0 <= row["charged_usd"] <= 1 or not 0 <= row["reserved_usd"] <= 1:
                raise ValueError("Invalid backup run accounting")
        for row in tables["web_events"]:
            event = PublicTraceEvent.model_validate_json(row["payload"])
            if event.run_id != row["run_id"] or event.seq != row["seq"] or event.run_id not in runs:
                raise ValueError("Invalid backup event relationship")
            from .web_store import EVENT_FIELDS
            if event.event not in EVENT_FIELDS or set(event.payload) - EVENT_FIELDS[event.event]:
                raise ValueError("Backup event contains unsupported public fields")
        for row in tables["web_revisions"]:
            revision = PlanRevision.model_validate_json(row["payload"])
            decision = Decision.model_validate_json(row["decision"])
            if revision.id != row["id"] or revision.run_id != row["run_id"] or revision.run_id not in runs or str(revision.date) != row["date"] or revision.plan != decision.plan.model_dump(mode="json"):
                raise ValueError("Backup revision identity mismatch")
            if row["outcome"] not in {"draft", "accepted", "rejected", "superseded"}:
                raise ValueError("Invalid revision state")
            if row["outcome"] in {"accepted", "superseded"} and any(v.severity == "block" for v in validate(build_context(temp, decision.date), decision.plan)):
                raise ValueError("Backup revision blocked by current rules")
            if row["outcome"] == "accepted":
                committed = decisions.get((row["date"], decision.arm))
                if committed is None or committed.plan != decision.plan:
                    raise ValueError("Accepted revision has no matching committed decision")
        for row in tables["web_feedback"]:
            FeedbackRecord.model_validate_json(row["payload"])
    finally:
        temp.close()
    preview_id = identifier("import")
    summary = {"preview_id": preview_id, "records": len(tables["records"]), "duplicates": 0,
               "profile": True, "counts": {}, "warnings": ["Restore requires an empty data store; external processing consent is reset."],
               "committed": False, "backup": True}
    with store.lock, store.connection() as db:
        db.conn.execute("INSERT INTO web_imports VALUES(?,?,0,?)", (preview_id, canonical({"summary": summary, "backup": backup}), now()))
        db.conn.commit()
    return summary


def restore_backup(store, db, preview_id, data):
    if db.count() or db.conn.execute("SELECT COUNT(*) FROM web_runs").fetchone()[0]:
        raise ValueError("Restore requires an empty store; export existing data first")
    tables = data["backup"]["tables"]
    db.conn.execute("BEGIN IMMEDIATE")
    try:
        for name in ("records", "decisions", "meta", "web_runs", "web_events", "web_revisions", "web_feedback", "web_provenance"):
            for original in tables[name]:
                row = dict(original)
                if name == "meta" and row["key"] not in ("profile",):
                    continue
                if name == "web_runs" and row["status"] not in ("completed", "cancelled", "failed", "interrupted"):
                    row["status"], row["reserved_usd"] = "interrupted", 0
                columns = list(row)
                db.conn.execute("INSERT INTO " + name + "(" + ",".join(columns) + ") VALUES(" + ",".join("?" for _ in columns) + ")", list(row.values()))
        db.conn.execute("UPDATE web_revisions SET outcome='rejected' WHERE outcome='draft'")
        db.conn.execute("UPDATE web_imports SET committed=1 WHERE id=?", (preview_id,))
        db.conn.commit()
    except Exception:
        db.conn.rollback()
        raise
    return dict(data["summary"], committed=True)


def seed_demo(store, day: date = date(2026, 3, 1)) -> dict:
    with store.lock, store.connection() as db:
        if db.count() or profile_from_db(db):
            raise ValueError("Demo requires an empty store to avoid mixing synthetic and personal data")
        adapter = SyntheticAdapter(seed=7, weeks=12, persona="master-endurance-38", end=day)
        ingest_all(db, [adapter], day.replace(year=day.year - 1), day)
        profile_to_db(db, adapter.profile)
        from .retrieve import ensure_index
        ensure_index(db)
    return {"date": day.isoformat(), "simulated": True, "seed": 7}
