from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .features import build_context
from .ingest import profile_from_db, profile_to_db
from .safety import quality
from .schema.records import Profile
from .web_data import commit_import, preview_import, seed_demo
from .web_models import Confirmation, FeedbackRecord, ImportCommit, ImportRequest, ProfileInput, RunRequest, Settings
from .web_runtime import RequestConflict, RunManager, capabilities
from .web_store import TERMINAL, WebStore, canonical, digest, identifier, now


def create_app(out_dir: str | Path = "out/web", *, demo: bool = False) -> FastAPI:
    store = WebStore(out_dir)
    manager = RunManager(store)
    if demo:
        with store.connection() as db:
            empty = db.count() == 0 and profile_from_db(db) is None
        if empty:
            seed_demo(store)

    @asynccontextmanager
    async def lifespan(app):
        yield
        await asyncio.to_thread(manager.close)

    app = FastAPI(title="Personal AI Coach", version="0.2.0", lifespan=lifespan)
    app.state.store, app.state.manager = store, manager

    @app.middleware("http")
    async def boundary(request: Request, call_next):
        hostname = request.url.hostname
        if hostname not in ("127.0.0.1", "localhost", "::1", "testserver"):
            return JSONResponse({"detail": "Local host only"}, status_code=403)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Cross-site requests are disabled"}, status_code=403)
        origin = request.headers.get("origin")
        if origin:
            expected = str(request.base_url).rstrip("/")
            allowed = {expected, "http://127.0.0.1:5173", "http://localhost:5173"}
            if origin not in allowed:
                return JSONResponse({"detail": "Origin rejected"}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            if request.headers.get("x-coach-client") != "local-ui":
                return JSONResponse({"detail": "Local client header required"}, status_code=403)
            total, parts = 0, []
            async for chunk in request.stream():
                total += len(chunk)
                limit = 64_000_000 if request.url.path == "/api/v1/imports" else 3_000_000
                if total > limit:
                    return JSONResponse({"detail": "Request exceeds size limit"}, status_code=413)
                parts.append(chunk)
            request._body = b"".join(parts)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Cache-Control"] = "no-store" if request.url.path.startswith("/api/") else "no-cache"
        response.headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse({"detail": "Invalid request fields", "fields": [".".join(str(x) for x in e["loc"]) for e in exc.errors()]}, status_code=422)

    @app.exception_handler(RequestConflict)
    async def conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    from xml.etree.ElementTree import ParseError
    from zoneinfo import ZoneInfoNotFoundError
    from sqlite3 import IntegrityError

    @app.exception_handler(IntegrityError)
    @app.exception_handler(ParseError)
    @app.exception_handler(ZoneInfoNotFoundError)
    @app.exception_handler(ValueError)
    async def bad_input(request, exc):
        return JSONResponse({"detail": "Invalid data or operation. Check field types, timezone and import format."}, status_code=422)

    @app.exception_handler(KeyError)
    async def missing(request, exc):
        return JSONResponse({"detail": "Resource not found"}, status_code=404)

    def idempotency(key: str | None):
        if not key or len(key) > 120 or not all(c.isalnum() or c in "_-" for c in key):
            raise HTTPException(400, "A 1–120 character Idempotency-Key is required")
        return key

    def idle():
        with store.connection() as db:
            if db.conn.execute("SELECT COUNT(*) FROM web_runs WHERE status IN ('queued','running')").fetchone()[0]:
                raise RequestConflict("Stop the active run before changing stored data or settings")

    @app.get("/api/v1/capabilities")
    def get_capabilities():
        result = capabilities(store.settings())
        with store.connection() as db:
            row = db.conn.execute("SELECT MAX(date) FROM records WHERE kind!='calendar'").fetchone()
        result["default_date"] = row[0] or date.today().isoformat()
        return result

    @app.get("/api/v1/context")
    def get_context(date: date):
        with store.connection() as db:
            profile = profile_from_db(db)
            q = quality(db, date)
            ctx = build_context(db, date, profile) if profile else None
            state = None
            if ctx:
                state = {"signals": ctx.signals.model_dump(mode="json"), "load": ctx.load.model_dump(mode="json"),
                         "calendar": {"max_session_min": ctx.calendar.max_session_min, "meeting_min": ctx.calendar.meeting_min,
                                      "travel": ctx.calendar.travel, "free_slots": [[str(a), str(b)] for a, b in ctx.calendar.free_slots]},
                         "nutrition": ctx.nutrition_state.model_dump(mode="json")}
                if q.status != "ready":
                    for field in ("readiness", "hrv_delta_sd", "rhr_delta_bpm", "sleep_debt_min"):
                        state["signals"][field] = None
                    state["load"] = None
                if not q.counts["sleep"]:
                    state["signals"] = {key: None for key in state["signals"]}
                if not q.counts["meal"]:
                    state["nutrition"] = None
            return {"date": date.isoformat(), "profile": profile.model_dump(mode="json") if profile else None,
                    "quality": q.model_dump(), "state": state, "revisions": store.revisions(date.isoformat())}

    @app.get("/api/v1/settings")
    def get_settings():
        return store.settings()

    @app.put("/api/v1/settings")
    def put_settings(settings: Settings):
        with store.lock:
            idle()
            store.save_settings(settings)
            store.prune()
        return settings

    @app.put("/api/v1/profile")
    def put_profile(body: ProfileInput):
        profile = Profile.model_validate(body.profile)
        from zoneinfo import ZoneInfo
        ZoneInfo(profile.timezone)
        with store.lock, store.connection() as db:
            idle()
            profile_to_db(db, profile)
            db.meta_set("data_origin", "imported")
        return profile

    @app.post("/api/v1/demo")
    def demo_data():
        with store.lock:
            idle()
            return seed_demo(store)

    @app.post("/api/v1/imports")
    def imports(body: ImportRequest):
        with store.lock:
            idle()
            return preview_import(store, body)

    @app.post("/api/v1/imports/commit")
    def import_commit(body: ImportCommit):
        with store.lock:
            idle()
            return commit_import(store, body.preview_id)

    @app.post("/api/v1/runs", status_code=202)
    def create_run(body: RunRequest, idempotency_key: str | None = Header(default=None)):
        return manager.start(body, idempotency(idempotency_key))

    @app.get("/api/v1/runs")
    def runs(conversation_id: str | None = None):
        with store.connection() as db:
            rows = db.conn.execute("SELECT id FROM web_runs" + (" WHERE conversation_id=?" if conversation_id else "") + " ORDER BY created_at DESC LIMIT 50", (conversation_id,) if conversation_id else ()).fetchall()
        return {"runs": [store.run(row[0]) for row in rows]}

    @app.get("/api/v1/runs/{run_id}")
    def get_run(run_id: str):
        run = store.run(run_id)
        if not run:
            raise HTTPException(404, "Run not found")
        return run

    @app.post("/api/v1/runs/{run_id}/cancel")
    def cancel_run(run_id: str):
        return manager.cancel(run_id)

    @app.get("/api/v1/runs/{run_id}/events")
    async def events(run_id: str, request: Request, after: int = Query(default=0, ge=0), last_event_id: str | None = Header(default=None)):
        if not store.run(run_id):
            raise HTTPException(404, "Run not found")
        if last_event_id:
            if not last_event_id.isdigit():
                raise HTTPException(400, "Invalid event cursor")
            after = max(after, int(last_event_id))
        async def stream():
            cursor, idle_ticks = after, 0
            while not await request.is_disconnected():
                batch = await asyncio.to_thread(store.events, run_id, cursor)
                for event in batch:
                    cursor = event["seq"]
                    yield f"id: {cursor}\nevent: {event['event']}\ndata: {canonical(event)}\n\n"
                state = await asyncio.to_thread(store.run, run_id)
                if not state or state["status"] in TERMINAL:
                    if not await asyncio.to_thread(store.events, run_id, cursor):
                        break
                    continue
                idle_ticks += 1
                if idle_ticks % 40 == 0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(0.1)
        return StreamingResponse(stream(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})

    @app.get("/api/v1/runs/{run_id}/replay")
    def replay_run(run_id: str):
        run = store.run(run_id)
        if not run or run["status"] != "completed" or not run["result"]:
            raise RequestConflict("Only completed recorded runs can be replayed")
        result = run["result"]
        revision = result.get("revision")
        if revision and digest(revision["plan"]) != result["replay"]["plan_hash"]:
            raise RequestConflict("Stored canonical plan hash differs")
        return {"result": result, "provider_calls": 0, "kind": "recorded_result_replay"}

    @app.get("/api/v1/plans")
    def plans(date: date | None = None):
        return {"revisions": store.revisions(date.isoformat() if date else None)}

    @app.post("/api/v1/plans/{revision_id}/accept")
    def accept(revision_id: str, idempotency_key: str | None = Header(default=None)):
        return manager.accept(revision_id, idempotency(idempotency_key))

    @app.post("/api/v1/plans/{revision_id}/reject")
    def reject(revision_id: str):
        with store.lock, store.connection() as db:
            row = db.conn.execute("SELECT outcome FROM web_revisions WHERE id=?", (revision_id,)).fetchone()
            if not row:
                raise KeyError(revision_id)
            if row[0] not in ("draft", "rejected"):
                raise RequestConflict("An accepted revision cannot be rejected retroactively")
            db.conn.execute("UPDATE web_revisions SET outcome='rejected' WHERE id=?", (revision_id,))
            db.conn.commit()
        return {"outcome": "rejected"}

    @app.post("/api/v1/feedback")
    def feedback(body: FeedbackRecord, idempotency_key: str | None = Header(default=None)):
        key = idempotency(idempotency_key)
        with store.lock, store.connection() as db:
            if body.revision_id and not db.conn.execute("SELECT id FROM web_revisions WHERE id=? AND outcome IN ('accepted','superseded') AND date=?", (body.revision_id, str(body.date))).fetchone():
                raise RequestConflict("Feedback must refer to an accepted revision for this date")
            prior = db.conn.execute("SELECT payload,id FROM web_feedback WHERE idempotency_key=?", (key,)).fetchone()
            if prior:
                if json.loads(prior[0]) != body.model_dump(mode="json"):
                    raise RequestConflict("Feedback key reused for different data")
                return {"id": prior[1], "saved": True}
            feedback_id = identifier("feedback")
            db.conn.execute("INSERT INTO web_feedback VALUES(?,?,?,?)", (feedback_id, key, body.model_dump_json(), now()))
            db.conn.commit()
        return {"id": feedback_id, "saved": True}

    @app.get("/api/v1/reports/weekly")
    def weekly(date: date, days: int = Query(default=14, ge=7, le=90)):
        since = date - timedelta(days=days - 1)
        with store.connection() as db:
            sleep = db.typed_records("sleep", since, date)
            workouts = db.typed_records("workout", since, date)
            decisions = {str(d.date): d for d in db.decisions_between(since, date)}
            feedback_rows = [json.loads(r[0]) for r in db.conn.execute("SELECT payload FROM web_feedback ORDER BY created_at")]
            q = quality(db, date)
        points = []
        for i in range(days):
            day = since + timedelta(days=i)
            nights = [s.total_min for s in sleep if s.date == day]
            minutes = sum(w.duration_min for w in workouts if w.start.date() == day)
            dec = decisions.get(str(day))
            feedback_today = [f for f in feedback_rows if f["date"] == str(day)]
            points.append({"date": str(day), "sleep_min": max(nights) if nights else None,
                           "workout_min": minutes, "planned_min": (dec.plan.training.duration_min if dec.plan.training else 0) if dec else None,
                           "intent": dec.plan.intent if dec else None,
                           "feedback": feedback_today[-1] if feedback_today else None})
        return {"simulated": q.simulated, "days": points, "notes": ["Observed workload is recorded minutes, not injury risk.", "No feedback is treated as missing, not nonadherence."]}

    @app.get("/api/v1/data/export")
    def export():
        return Response(canonical(store.export()), media_type="application/json", headers={"Content-Disposition": 'attachment; filename="coach-backup.json"'})

    @app.delete("/api/v1/data")
    def delete(body: Confirmation):
        if body.confirmation != "DELETE ALL MY COACH DATA":
            raise HTTPException(400, "Exact deletion confirmation is required")
        with store.lock:
            idle()
            store.delete_all()
        return {"deleted": True}

    frontend = Path(os.environ.get("COACH_FRONTEND", Path(__file__).resolve().parents[1] / "frontend" / "dist"))
    if (frontend / "assets").exists():
        app.mount("/assets", StaticFiles(directory=frontend / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404, "Unknown API endpoint")
        if not (frontend / "index.html").exists():
            return JSONResponse({"detail": "Frontend not built. Run npm install and npm run build in frontend/, or use the Vite development server."}, status_code=503)
        return FileResponse(frontend / "index.html")

    return app
