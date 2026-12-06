# Interactive release 0.2 — contracts, evidence and operations

This is a local synthetic-demo release, not approval for real-user or public deployment. The implementation extends P9–P15 of the enhanced plan with a safe supported subset where live credentials, Docker and independent expert review are unavailable. No paid model/search calls, Git commits, pushes or deployments were performed.

## Execution and trust boundaries

```mermaid
sequenceDiagram
    participant UI as Browser
    participant API as Local API
    participant DB as SQLite
    participant W as Single run worker
    participant P as Simulator / opted-in provider
    UI->>API: POST run + idempotency key
    API->>DB: Check duplicate, reserve budget, persist queued run
    API-->>UI: 202 + run ID
    UI->>API: GET events?after=lastSeq
    API-->>UI: Durable real-stage SSE events
    W->>DB: Snapshot records/context
    W->>W: Escalation, applicability and missing-data checks
    alt Insufficient or unsupported context
        W->>DB: Store abstention/escalation + one terminal event
    else Supported data
        W->>P: Typed bounded proposals
        P-->>W: Structured candidate fields
        W->>W: Validate, bounded repair, score, select
        W->>DB: Store reviewable revision, evidence and context hash
        W->>DB: Store completed result + one terminal event
    end
    UI->>API: Explicit accept + idempotency key
    API->>DB: BEGIN IMMEDIATE
    API->>API: Fresh context hash, consent and current-rule checks
    API->>DB: Save decision + mark revision accepted + supersede prior
    API->>DB: COMMIT
    API-->>UI: Accepted revision
```

The model never owns a database write operation. Research text cannot change rule thresholds or commit a plan. An output passing the gate satisfies only the configured software predicates. Both preflight and acceptance check symptoms; a gate is not a diagnosis or an injury-prevention guarantee.

### Mode and failure semantics

- `auto`: deterministic task routing, visible effective mode/reason; it respects Search off.
- `instant`: rules-only single-candidate plan, or two-card explanation.
- `thinking`: two candidate plans, or four-card contextual explanation.
- `deep_thinking`: three candidates, or eight cards using multiple retrieval questions.
- `web_search`: one public-topic query; research-only.
- `search_thinking`: two public queries plus local evidence and up to three candidates.
- `deep_research`: three public queries and an extractive report, never acceptance.

Search depth is a fixed bounded ladder of topic, review and uncertainty queries. Independent contradiction adjudication, learned embeddings and adaptive expert synthesis are not implemented. Up to two page fetches run concurrently, with six unique sources, 512 KiB/source, three redirects and an eight-second network-operation timeout. DNS responses must resolve exclusively to global IPs; the connection is pinned to a validated address and every redirect is rechecked. Redirects drop authorization headers. Search failures are visible, and an unfetched snippet is labeled as such. Retrieved source IDs identify actual retrieved excerpts, not independently verified claims.

A hosted explanation ranks evidence IDs and cannot supply arbitrary prose. Hosted planning uses the original typed harness. Strict JSON-schema support must be confirmed for the chosen provider; mere endpoint configuration is not a compatibility test. Only Auto effort is enabled. Provider token streaming is disabled; `answer.delta` is reserved in the schema but not emitted by the current provider path. Plain text rendering intentionally replaces incremental Markdown to avoid unsafe HTML/link interpretation.

One run executes at a time. HTTP model timeout is 20 seconds. Connection failure gets at most one retry before a response; timeouts/429/5xx are not automatically retried because billing may be uncertain. Schema repairs have their own maximum of two. A cancelled run stops scheduling and cannot produce an acceptable revision; synchronous in-flight HTTP may still complete. Restarted queued/running runs become `interrupted`, not silently resumed. Unknown hosted cost is pessimistically charged at the reservation cap. There is no silent provider fallback or privacy-policy change.

## API contract

Authoritative request models: `coach/web_models.py`; handlers: `coach/api.py`; run semantics: `coach/web_runtime.py`. FastAPI serves the machine-readable schema at `/openapi.json`. Base path is `/api/v1`.

Every mutation requires `X-Coach-Client: local-ui`. Run creation, acceptance and feedback also require a 1–120 character alphanumeric/underscore/hyphen `Idempotency-Key`. Reusing a key with a different request fails. A same-revision repeated acceptance returns the accepted state without duplicating the decision.

| Method and path | Input / effect |
|---|---|
| `GET /capabilities` | Actual configured providers, supported modes/efforts, consent state, default date and limitations. |
| `GET /context?date=YYYY-MM-DD` | Profile, quality, missingness, derived state and revisions. Missing derived values are null, not normal physiological values. |
| `GET/PUT /settings` | Typed consent, budget, retention, appearance and display-timezone settings; no secrets. |
| `PUT /profile` | `{profile: {...}}`; validates profile and IANA timezone, invalidates synthetic trust. |
| `POST /demo` | Seed 12 synthetic weeks ending 2026-03-01 only into an empty store. |
| `POST /imports` | `{format, content, filename, timezone}`; validate and store preview, no primary-record write. |
| `POST /imports/commit` | `{preview_id}`; atomic commit, stale-preview rejection, idempotent repeat. |
| `POST /runs` | `RunRequest`; returns 202 and durable run state. |
| `GET /runs` | Latest 50 runs, optionally `conversation_id`. |
| `GET /runs/{id}` | Durable state and final result. |
| `GET /runs/{id}/events` | SSE; `after` query or `Last-Event-ID` numeric cursor. |
| `POST /runs/{id}/cancel` | Idempotent cancellation; no decision write. |
| `GET /runs/{id}/replay` | Completed recorded result, canonical plan-hash check, zero model calls. |
| `GET /plans?date=...` | Versioned revisions and authoritative outcomes. |
| `POST /plans/{id}/accept` | Fresh validation and atomic acceptance. |
| `POST /plans/{id}/reject` | Reject only draft/already rejected revision; accepted history is immutable. |
| `POST /feedback` | Date, adherence, optional effort/duration/note and accepted revision ID. |
| `GET /reports/weekly?date=...&days=14` | 7–90 days of recorded sleep/workout minutes, accepted plan and latest feedback. |
| `GET /data/export` | Version-2 JSON backup download, excluding credentials and response caches. |
| `DELETE /data` | `{confirmation: "DELETE ALL MY COACH DATA"}`; explicit destructive confirmation. |

Example run request:

```json
{"message":"Create a balanced plan for my day","date":"2026-03-01","mode":"thinking","provider":"sim","search":false,"effort":"auto","task":"plan","max_usd":0.05}
```

`task` supports auto/question/plan/adjust/sources/research. Adjustments can include `duration_cap_min` (10–240) or `rest`. Messages are limited to 4,000 characters. Plan outcomes are draft/accepted/rejected/superseded/insufficient_data/escalated; a run completing with abstention is still a successfully completed run, not a provider error. Statuses are queued/running/completed/failed/cancelled/interrupted. HTTP 409 means state/capability/idempotency conflict, 422 invalid data, 413 oversized request, 403 rejected local boundary, 404 missing resource. Error bodies do not echo sensitive validation values or stack traces.

### Event envelope and recovery

```json
{"schema_version":1,"run_id":"run_example","conversation_id":"conv_example","seq":17,"event":"tool.completed","timestamp":"2026-12-05T10:00:00Z","span_id":"run_example:retrieve","parent_span_id":null,"stage":"retrieve","status":"completed","payload":{"tool":"search_guideline","hits":6}}
```

The example is a schema illustration, not an execution trace. Event payload fields are allowlisted by event type in `web_store.EVENT_FIELDS`. Event names include run/stage/tool lifecycle, route selection, query/source provenance, validation, draft, answer completion and budget updates. The public projection excludes raw prompts, hidden reasoning, raw tool arguments, credentials and stack traces. User chat, draft snapshots and source excerpts remain sensitive local data outside this projection.

Each run owns a monotonically increasing sequence. Terminal state and exactly one terminal event are persisted in one transaction. SSE drains durable events before closing; heartbeats are comments rather than activity. Batches and the UI timeline are limited to 256 events, but the database retains the durable stream. The browser validates run IDs/sequences, deduplicates and resumes from its cursor with three connection attempts. Malformed/oversized frames fail visibly. Reloading a historical run retrieves its persisted events; no token animation is fabricated.

## Data dictionary, provenance and migrations

| Storage | Important fields / meaning |
|---|---|
| `records` | ID, kind, event date, source, canonical JSON and content hash; source exports become typed sleep/workout/calendar/meal/body/note records. |
| Profile in `meta` | Athlete ID, mass kg, height cm, HR anchors bpm, TDEE kcal, sleep need minutes, declared constraints, birth year and IANA timezone. Defaults are not independently verified measurements. |
| `web_provenance` | Record ID, import timestamp, original source, source timezone, schema version, canonical unit mapping and `user_import`/`not_independently_verified` flags. |
| `decisions` | Date/arm and validated `Decision`: plan, violations, trace/model/cost metadata. CLI and accepted web results share this contract. |
| `web_runs` | IDs, status, request hash/idempotency key, request/result, creation/update times, reserved and charged estimated USD. |
| `web_events` | Unique `(run_id, seq)` plus the public event JSON. |
| `web_revisions` | Unique date/version, run ID, context hash, frozen snapshot, plan/evidence/verdicts, Decision, outcome and unique acceptance key. |
| `web_feedback` | Idempotency key, date, followed/partial/skipped, optional RPE 1–10, actual duration minutes and note. |
| `web_imports` | Validated preview payload, base hash, commit marker and creation time; never a user-supplied filesystem path. |
| `web_migrations` | Version 1 run/event/revision infrastructure; version 2 import provenance. Applied idempotently at startup. |
| `cache` | Original CLI response cache. Web workers use a snapshot-local ephemeral response cache and do not copy it back to persistent storage. |

Sleep times and workout/calendar starts carry offsets on import. Naive input requires a declared IANA source timezone; DST overlaps/gaps are rejected unless disambiguated. ICS recurrences must be expanded externally. Exact duplicate measurements ignore source labels; differing overlapping cross-device workouts/sleep are rejected rather than silently counted twice. Apple sleep segments are unioned and kcal is never interpreted as TRIMP. Fixture support is not proof of compatibility with every Apple export version or unit combination.

Event-date cutoffs exclude future physiological observations; known future calendar events may affect feasibility. Imported-at timestamps are separate metadata, not substitute event times. A draft stores its context snapshot and current rules hash. This is not a bitemporal database: historical views may change after backfill, and legacy local-wall-clock feature arithmetic has DST limitations. There is no as-of-import-time reconstruction guarantee.

Synthetic trust is set only by the synthetic adapter, never by an imported source string. Any personal import or profile change marks the store imported; backups do not restore synthetic trust or external-processing consent. Source provenance is explicit for new imports; legacy rows do not retroactively acquire verified provenance.

## Threat model and safety limits

| Boundary / threat | Implemented controls | Residual risk |
|---|---|---|
| Website attacking local API | Loopback Host allowlist; Origin and Sec-Fetch-Site checks; required mutation header; no permissive CORS; CSP/frame/no-sniff headers. | Not authentication. A hostile local process/account or a malicious trusted loopback origin is outside the boundary. |
| Malicious file | Typed validation, 2 MB source/32 MB backup caps, bounded request body, safe YAML, XML DTD/entity/NUL rejection, no arbitrary paths, SQL parameters, preview/commit. | Very large archives require offline restore; malformed vendor units outside tested fixtures remain unsupported. |
| Prompt injection / unsafe requests | Preflight, typed tools, no model writes, allowlisted evidence IDs, independent gate and acceptance revalidation; text-only UI. | Lexical symptom detection can both miss and overflag; model rationale is not a clinical safety proof. |
| Web SSRF / redirects | Public HTTPS/443 only, global DNS checks, pinned IP, redirect checks and credential stripping, response/concurrency bounds. | DNS lookup and slow-drip behavior are not a guaranteed whole-run deadline; provider/network availability remains external. |
| Sensitive logs / secrets | Allowlisted traces/events, generic errors, server-only credentials, opt-in processing; no raw model prompts written by API workers. | SQLite conversations/context/backups are sensitive and unencrypted; filesystem/OS account protection is required. |
| Duplicate/cancelled/stale commits | Unique keys, context hash, completed-draft requirement, short write transaction, fresh rule check. | Multiple server processes pointed at one store are unsupported; always workers=1. |
| Runaway spending | One worker, run/daily reservation, finite prices, pre-call conservative token bounds, bounded repairs; pessimistic unknown-cost charging. | Billing may differ; search charges are separate and are not included in model caps. |
| Data loss | Preview before import, empty-store-only restore, exact deletion confirmation, transactional writes. | Disk failure, user-exported copies and secure disk erasure are not handled. |

No claim is made of clinical efficacy, medical-device status, regulatory compliance, universal escalation recall or public-hosting safety. Current numeric thresholds and self-authored cards require qualified external review. Pregnancy, minors, significant illness, medication interactions and eating-disorder concerns are outside supported prescriptive scope. A single readiness/HRV/ACWR value is never a diagnosis. Negated or hypothetical urgent phrases may deliberately trigger conservative escalation; false-positive rates have not been independently measured.

## Operations and configuration

1. Install/build/start using the README. Keep the store on a private local filesystem. The default is `127.0.0.1:8000`, one Uvicorn worker and no access log.
2. Seed only a separate empty demo directory. Do not combine synthetic and real health records.
3. Configure model/search credentials only in the process environment. Enable the corresponding explicit consent in Settings. Never put keys into frontend code, JSON backups or shell history.
4. Use `COACH_DATA` and `COACH_FRONTEND` for non-editable installations. Model configuration is `COACH_BASE_URL`, `COACH_API_KEY`, `COACH_MODEL`, `COACH_PRICE_IN`, `COACH_PRICE_OUT`; optional search uses `COACH_SEARCH_URL`, `COACH_SEARCH_KEY`.
5. Settings defaults: run $0.05, daily $0.50, retention 30 days, display Europe/London, light appearance, all consent/applicability confirmations false. The profile timezone controls planning; display timezone only formats UI timestamps.
6. Stop before changing the database offline. Ctrl+C initiates worker shutdown; in-flight HTTP may take its configured timeout. Restart marks orphaned work interrupted, retains completed decisions and does not retry paid calls automatically.
7. Export through Data before destructive changes. The UI supports version-2 backups up to 32 MB; larger stores require an offline SQLite backup/copy while stopped. A backup is sensitive data and must remain private.
8. Restore a JSON backup into an empty workspace via preview/commit. Validation checks typed records, relationships, event allowlists and accepted decisions against current rules. Restored draft revisions become rejected and external consent resets. For rollback of application/migrations, stop the server and restore a pre-upgrade database copy; there is no destructive automatic down-migration.
9. Retention prunes expired previews and terminal runs unlinked to revisions. Accepted history and associated evidence/context remain until explicit deletion. Delete clears primary records, revisions/events/feedback, cache/meta and known server-owned trace/plan/feature/replay/import files, checkpoints WAL and vacuums. Exported copies elsewhere are not removed; this is not secure disk erasure.
10. If UI assets are absent, build `frontend/` rather than reinstalling the database. A stale draft requires regeneration, a conflicting import requires selecting an authoritative source, and missing data requires importing known measurements—not overriding the gate.

## Evaluation methodology and issue ledger

The reproduced original baseline had 314 Python tests passing in 66.11 seconds. Its seed-7 scenario evaluation used 33 cases per arm: full 33/33, no_retrieval 33/33 and rules_only 25/33. Rules-only is not scored as if it retrieved citations. Its simulated judge means were 24.061/22.061/20.758; costs were simulated, not invoices. Keep historical report artifacts immutable.

The release adds API/import/security tests and browser journeys; all are deterministic/fixture or synthetic tests. No hosted trial is mixed into those metrics. Retrieval uses the frozen 54-query set; calibration and holdout labels remain distinct. A zero final block count partly follows from gating, so report raw proposals, repairs, abstentions and final blocks separately. The small authored sets have no measured clinical external validity; Cohen kappa is not clinical agreement. Longitudinal simulation measures behavior only under its hidden-model assumptions.

| Priority | Finding | Resolution / regression evidence |
|---|---|---|
| High | Raw prompts and responses persisted in traces | Default disk/public allowlists; API response caches remain ephemeral; redaction tests. Sensitive local snapshots explicitly documented. |
| High | Missing data/red flags could still produce numeric targets | Preflight abstention/escalation on web and CLI; no numeric plan or decision for tested urgent contexts. Same-day recent conversation and feedback included. |
| High | Drafts could be mistaken for commitments | Separate revision table; atomic explicit acceptance; stale/cancelled/incomplete revisions rejected; idempotency tested. |
| High | Import source could spoof synthetic trust | Adapter-owned origin marker; imported source labels cannot bypass consent. |
| High | Nonfinite/negative pricing could weaken budget accounting | Finite nonnegative hosted price validation; pre-call refusal updates exceeded state; unknown interrupted spend is reserved pessimistically. |
| High | Apple workout kcal treated as TRIMP | Removed; native workout units/offsets and sleep unions tested. |
| High | ICS discarded offsets and silently repaired invalid intervals | Preserve offsets/TZID; reject recurrence, reversed intervals and unresolved DST. |
| High | XML/YAML/HTML/SSRF and forged backup attack surfaces | Safe parsers, plaintext render, destination validation, restore relationship/rule checks and adversarial fixtures. |
| Medium | SSE could close between final event fetch and terminal status | Drain durable events again before close; cursor/terminal and browser dropped-connection checks. |
| Medium | Instant accepted plans omitted from weekly default arm | Canonical interactive accepted decisions use full arm; execution mode remains separately recorded. |
| Medium | Adjustment rationale described prior session | Regenerate adjusted rationale, rest fueling and fresh gate validation; rest-day regression. |
| Medium | Low-contrast secondary text and mobile inaccessible scroll region | Darker text tokens and labeled keyboard-focusable table; axe and keyboard browser tests. |
| Release blocker | Live provider/search, independent health/security/privacy review, real export review | Not performed. Do not promote synthetic-demo success to real-user/production approval. |
| Packaging limitation | Docker executable absent | Multi-stage image authored, build/run unverified. Python wheel built separately. |

## Measured verification — 2026-12-05

Reference machine: Windows 10 build 26200, Python 3.11.0, 8 logical CPUs, approximately 8 GiB RAM. Heavy jobs ran serially. The existing global environment used FastAPI 0.110.0, Starlette 0.36.3, Uvicorn 0.29.0, httpx 0.27.0 and Pydantic 2.6.4; it is older than the new declared web dependency minimums, so clean-install compatibility is checked separately rather than inferred.

| Check | Observed result |
|---|---|
| Full existing-environment Python suite | **373 passed**, 39.51 s; 31 httpx/TestClient deprecation warnings, no failures. |
| Clean documented installation | Fresh virtualenv + `pip install -e ".[dev,web]"`: **373 passed**, 37.24 s; one Starlette/httpx deprecation warning. FastAPI 0.165.2, Starlette 1.10.0, Uvicorn 0.55.0, httpx 0.29.0, Pydantic 2.14.4. |
| Production frontend build | TypeScript + Vite passed, 1.14 s; JS 266.46 kB / 82.86 kB gzip, CSS 26.02 kB / 6.13 kB gzip. |
| Edge/Playwright | **7 passed**, 42.0 s, one worker: draft/evidence/accept/rest adjustment/reject/feedback/import preview/settings, three viewport audits, reconnect + keyboard, dark mode and urgent prompt injection. |
| Accessibility scans | No axe violations under WCAG 2 A/AA and 2.1 AA tags in the tested five views at 390/768/1440 px, plus dark mode. No unintended page-width overflow. Not a full WCAG 2.2 certification or assistive-technology audit. |
| Retrieval | 68 cards; recall@6 **0.944**, MRR **0.790**, 54 frozen authored queries. |
| Scenario evaluation | Full **33/33**, no_retrieval **33/33**, rules_only **25/33**; unchanged action accuracy vs reproduced baseline; zero final blocking violations per arm. |
| Regression gate | **PASS** comparing `out/enhanced-baseline/reports/scenarios-20261205-212703.yaml` with `out/release-eval/reports/scenarios-20261205-221555.yaml`. |
| Judge | Means full **24.061**, no_retrieval **22.061**, rules_only **20.758**; calibration kappa **0.9794** over 40 plans (two coherence disagreements), holdout **0.9267** over 21 plans (four disagreements; coherence 0.7273). Labels were not tuned to erase disagreements. |
| Full-arm scenario repair/invention | Repair rate **0.6667**; all 33 rationales passed the deterministic no-invented-number check. This is fixture performance, not general hallucination prevention. |
| 12-week full/exact/seed-7 season | 84 days in 16.1 s: **35 proposed blocking days**, **35 repaired days**, **0 final blocking days**, 0 escalated days; 10/12 weeks with rest, max ACWR 1.268, peak fatigue 0.8071, model performance gain 0.0012. Matches the historical full/exact cell. |
| Scenario simulated cost totals | Full $0.022747, no_retrieval $0.014500, rules_only $0; season $0.0797. **Actual model/search spend: $0**, no paid calls. |
| Python wheel | Built `coach-0.2.0-py3-none-any.whl`; inspected rule YAML and SQL migration inclusion. Editable checkout remains the quickstart; external data/frontend assets are not bundled. |
| Docker / live models / live search | **Not run**: Docker executable unavailable; no approved/configured live-service smoke suite was used. |

The original evaluation pipeline intentionally preserves its older red-flag rest-plan scenarios for baseline comparison; public CLI/web entry points now abstain before producing numeric plans. Therefore scenario-eval escalation and API preflight abstention are distinct measurements, not one combined safety percentage. Rules-only's eight scenario failures remain visible and were not hidden by changing targets.

### Local performance

One sequential HTTP client against a warm synthetic server, 30 reads/endpoint and 20 complete runs/mode, no concurrent browser/pytest/eval/sim. These are measurements, not service-level guarantees.

| Operation | p50 | p95 |
|---|---:|---:|
| Capabilities read | 6.21 ms | 7.02 ms |
| Context read | 33.59 ms | 43.48 ms |
| Weekly report read | 15.92 ms | 18.78 ms |
| Instant first durable activity | 43.89 ms | 75.87 ms |
| Thinking first durable activity | 62.49 ms | 85.32 ms |
| Instant completion | 558.85 ms | 729.29 ms |
| Thinking completion | 882.95 ms | 1335.35 ms |

API process peak working set was **73.06 MiB**, current working set 42.41 MiB, measured with Windows process counters. This excludes browser/build processes and is not whole-machine peak RAM. First activity met the proposed 500 ms p95 target; reads met 300 ms p95. Hosted TTFT is **not applicable/unmeasured**, since no live tokens were streamed.

Reproduce with `python scripts/measure_interactive.py --pid SERVER_PID` against an isolated synthetic server. It writes `out/interactive-performance.json` and checks complete SSE sequence continuity. API fixtures separately verify cancel-before-commit, terminal-event uniqueness, cursor resume, restart interruption, stale acceptance, import conflicts, backup/deletion, privacy redaction and SSRF rejection.

### Visual evidence and reproduction

- [Interactive GIF](interactive-demo.gif): eight real application screenshots, 960×675, 14.4-second loop; no fabricated searches or token animation.
- [Today](interactive-today.png), [dark settings](interactive-dark.png), [mobile](interactive-mobile.png): synthetic data only.
- `node capture-demo.mjs` from `frontend/` captures frames after actual browser actions; encode the PNGs with Pillow or ffmpeg. `out/interactive-frames/` contains the source captures.
- Scenario report: `out/release-eval/reports/scenarios-20261205-221555.yaml`; season: `out/release-sim/sim/full_exact_s7.yaml`; performance: `out/interactive-performance.json`.

### Release interpretation

The local synthetic demo is implemented and tested. Real-user release remains blocked on independent health/security/privacy review, consented real-export validation and any required live-provider compatibility/billing tests. Full assistive-technology testing, multi-process/public hosting, Docker runtime, provider token streaming, adaptive expert research synthesis and bitemporal import-time replay are outside verified scope. Known lexical escalation false positives and the eight rules-only scenario failures remain documented, not silently tuned away. The work was not independently reviewed by another agent or domain expert.
