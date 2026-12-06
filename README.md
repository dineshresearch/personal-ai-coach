# Personal AI Coach

A local-first application for reviewing training, nutrition, and recovery plans informed by wearable data and calendar constraints. Coach combines typed agent proposals, retrieved evidence, deterministic validation, and explicit human approval in a React interface backed by FastAPI and SQLite.

Run the synthetic demo on a laptop CPU without an API key, GPU, or paid service. The default backend is a deterministic simulator, not a locally running language model; hosted models and public search are optional integrations.

> **Research prototype, not medical advice.** Readiness scores, nutrition targets, workload thresholds, and internal guideline cards are unreviewed heuristics. Passing validation does not establish medical safety. Use synthetic data for evaluation; real-user deployment requires independent health, security, and privacy review.

[Demo](#application-demo) · [Features](#application-features) · [Architecture](#system-architecture) · [Setup](#run-locally) · [Evaluation](#tests-and-evaluation) · [Documentation](#project-documentation)

## Application demo

The recording shows the actual application using synthetic data: generate a draft, inspect evidence, accept a plan, request an adjustment, and explore the workspace.

![Coach demo showing plan review, evidence, adjustments, trends, and settings](docs/interactive-demo.gif)

Additional screenshots: [Today](docs/interactive-today.png), [dark appearance](docs/interactive-dark.png), and [mobile layout](docs/interactive-mobile.png).

## Application features

Use five connected views to inspect inputs, review recommendations, and manage local data.

| Workspace | Capabilities |
|---|---|
| **Today** | Review data quality, readiness estimates, and available calendar windows. Generate, adjust, accept, or reject a dated plan. |
| **Coach** | Ask contextual questions, choose an execution mode, inspect evidence, follow run activity, cancel execution, and revisit history. |
| **Trends** | Compare recorded sleep and workouts with accepted plans. Record adherence, actual duration, and perceived effort. |
| **Data** | Preview and validate imports, commit selected records, export a backup, restore into an empty store, or delete local application data. |
| **Settings** | Manage external-processing consent, applicability confirmations, budgets, retention, display timezone, and appearance. |

The planning workflow separates proposals from persisted decisions:

- **Review before acceptance**: Drafts do not change accepted plans. Acceptance rechecks current context, consent, and rules within an atomic transaction.
- **Evidence-linked results**: Inspect retrieved guideline cards and personal precedents alongside validation results.
- **Missing-data handling**: Insufficient coverage produces an abstention instead of invented numeric targets. Tested urgent contexts suppress planning.
- **Resumable activity**: Server-sent events (SSE) report orchestration stages, support cursor-based reconnection, and persist run outcomes.
- **Local evaluation**: Exercise scenario tests, recorded-result replay, retrieval benchmarks, and a 12-week synthetic simulator without external calls.

### Execution modes

Modes change execution depth and tool access. Unavailable integrations appear disabled with an explanation.

| Mode | Execution behavior |
|---|---|
| Auto | Routes plans and adjustments to Thinking, and other questions to Instant. Search preference can change the route. |
| Instant | One deterministic planning candidate; two-card retrieval for local explanations. |
| Thinking | Two planning candidates; four-card contextual retrieval for questions. |
| Deep Thinking | Three candidates; eight-card, multi-query retrieval and a concise review summary. |
| Web Search | One bounded public query with source extraction and citations; no plan commitment. |
| Search + Thinking | Two public queries, local evidence, and three planning candidates when requested. |
| Deep Research | Up to three public queries and six deduplicated pages, with extractive synthesis, evidence gaps, and a stop reason. No automatic plan commitment. |

Search requires server-side configuration, consent, and **Search on**. Public evidence does not override deterministic rules. Hosted explanations select retrieved evidence IDs; the application renders the corresponding source excerpts rather than unconstrained model advice.

Deep Research uses a bounded query ladder, not an autonomous literature review or expert contradiction analysis. Hosted token streaming and reasoning-effort controls remain disabled pending provider verification. Activity events describe actual execution, not simulated typing or private model reasoning.

## System architecture

The frontend calls a loopback-only API. A single execution worker builds drafts; a separate acceptance path validates and persists decisions.

```mermaid
flowchart TD
    UI[React and TypeScript workspace] --> API[Loopback FastAPI service]
    API --> IMPORT[Preview, normalize, validate, and commit imports]
    IMPORT --> DB[(SQLite: records, provenance, runs, events, revisions)]
    API --> PREFLIGHT[Applicability, symptoms, and data-quality checks]
    PREFLIGHT -->|Abstain or escalate| UI
    PREFLIGHT --> ROUTE[Mode router, single worker, and budgets]
    ROUTE --> CTX[Frozen context and derived features]
    DB --> CTX
    CTX --> RET[Hybrid retrieval and personal precedents]
    ROUTE --> WEB[Optional bounded public HTTPS research]
    WEB --> EVIDENCE[Cited source excerpts]
    EVIDENCE --> UI
    RET --> AGENTS[Typed training, nutrition, and recovery proposals]
    AGENTS --> GATE[Validate, repair, score, and select]
    GATE --> DRAFT[Reviewable draft, evidence, and context hash]
    DRAFT -->|Explicit acceptance| ACCEPT[Recheck context, consent, and rules]
    ACCEPT -->|Atomic transaction| DB
    ROUTE --> EVENTS[Allowlisted durable events]
    EVENTS -->|SSE with cursor resume| UI
    DB --> EVAL[Replay, evaluation, and simulation]
```

The model has no decision-write tool. Acceptance rejects stale drafts, and cancellation prevents acceptance and new calls. An already-running synchronous provider request may continue until its timeout.

### Technology stack

Each layer runs locally; optional external integrations stay behind server-side configuration and consent.

| Layer | Technologies |
|---|---|
| Frontend | React 19, TypeScript, Vite, SVG charts |
| API and contracts | Python, FastAPI, Uvicorn, Pydantic |
| Persistence | SQLite with write-ahead logging, revision history, and durable events |
| Retrieval | BM25 lexical ranking, deterministic hashed n-grams, and reciprocal rank fusion |
| Planning | Typed proposals, 23 configurable rules including 12 blocking rules, and 68 internal guideline cards |
| Verification | pytest, Playwright, axe-core, scenario evaluation, and synthetic longitudinal simulation |

## Run locally

Install from a source checkout. Initial dependency installation requires network access; the synthetic runtime does not.

### Prerequisites

Use the following tools:

- Python 3.11 or newer
- Node.js 22.12 or newer with npm
- A current web browser

Run all commands from the repository root. Docker and `make` are optional.

### 1. Create a Python environment

Create an isolated environment for the backend:

```bash
python -m venv .venv
```

Activate it in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

For Git Bash on Windows, use `source .venv/Scripts/activate` instead.

### 2. Install dependencies and build the frontend

Install the backend, test tools, and locked frontend dependencies:

```bash
python -m pip install -e ".[dev,web]"
npm --prefix frontend ci
npm --prefix frontend run build
```

### 3. Start the synthetic demo

Launch the API and built frontend from the same local service:

```bash
python -m coach.cli --out out/interactive-demo serve --demo --port 8000
```

Open the [local application](http://127.0.0.1:8000). The demo seeds an empty store with twelve weeks of synthetic records ending **March 1, 2026**, using seed 7. The interface selects that date automatically; `--demo` never overwrites a populated store.

Try the following workflow:

1. Open **Today** and select **Build today’s plan**.
2. Inspect the draft, evidence, and applied constraints.
3. Accept the plan or request an adjustment before accepting.
4. Open **Trends** to inspect recorded history and add feedback.
5. Open **Data** and **Settings** to explore imports, backups, and preferences.

Stop the server with `Ctrl+C`. Restart with the same command to retain plans and history. **Do not expose this unauthenticated service to a public network.**

### Frontend development

Keep the API running on port 8000, then start Vite in another terminal:

```bash
npm --prefix frontend run dev
```

Open the [Vite development frontend](http://127.0.0.1:5173). Vite proxies `/api` requests to the backend.

## Import data and configure integrations

The synthetic demo requires no credentials. Evaluate imports and external services separately before considering real-user use.

### Local imports

To create an empty workspace, omit `--demo` and choose a separate output directory:

```bash
python -m coach.cli --out out/personal serve --port 8000
```

The **Data** view supports JSONL measurements, ICS calendars, food CSV, Apple Health XML, and profile YAML. Review the preview before committing. Included fixtures are fabricated parser examples, not a complete planning dataset or consented device exports.

Planning currently requires a profile, a 28-day history span, workouts, calendar records, and recent nutrition. It also requires at least seven recent sleep records with heart-rate variability and resting heart rate. These prototype coverage checks do not establish clinical suitability.

Expand recurring calendar events before import. Ambiguous daylight-saving timestamps require explicit offsets. Confirm adult status and supported scope in **Settings** only when applicable.

### Optional hosted models and search

Configure integrations in the server process environment. The application does not automatically load `.env` files; never place credentials in frontend code or source control.

| Variable | Purpose |
|---|---|
| `COACH_BASE_URL` | OpenAI-compatible endpoint supporting strict JSON-schema chat completions |
| `COACH_API_KEY` | Server-side model credential |
| `COACH_MODEL` | Explicit hosted model identifier |
| `COACH_PRICE_IN`, `COACH_PRICE_OUT` | Finite, nonnegative USD prices per million input and output tokens |
| `COACH_SEARCH_URL`, `COACH_SEARCH_KEY` | Public HTTPS Brave-compatible search endpoint and subscription credential |
| `COACH_DATA` | Override the authored corpus, scenarios, and labels directory |
| `COACH_FRONTEND` | Override the built frontend directory |

Enable hosted-processing and search consent separately in **Settings**. Defaults are $0.05 per run and $0.50 per day. The offline simulator incurs no provider charges; its reported costs are illustrative.

Hosted accounting uses configured prices, conservative reservations, and returned token usage. It does not guarantee the provider’s final bill, and search charges are outside the model ledger. No live model or search calls were used for the reported release verification.

Real-data command-line planning additionally requires `COACH_ADULT_CONFIRMED=1` and `COACH_APPLICABILITY_CONFIRMED=1`. Hosted command-line execution also requires `COACH_HOSTED_CONSENT=1`.

## Tests and evaluation

The recorded release checks use fixtures and synthetic data. See the [verification report](docs/interactive-release.md#measured-verification--2026-12-05) for methodology, environment details, and limitations.

| Check | Recorded result |
|---|---|
| Python suite | 373 tests passed in both existing and fresh virtual environments |
| Browser journeys | 7 Playwright tests passed in Microsoft Edge |
| Frontend build | TypeScript and Vite build passed |
| Accessibility scans | No axe violations in tested views at 390, 768, and 1440 px, including dark-mode checks |
| Scenario evaluation | `full`: 33/33; `no_retrieval`: 33/33; `rules_only`: 25/33 |
| Regression comparison | Passed against the reproduced baseline |
| Retrieval benchmark | Recall@6: 0.944; mean reciprocal rank: 0.790 across 54 authored queries |
| 12-week simulation | 84 days; 35 proposed blocking days repaired; zero final blocking days |

These results are not clinical validation, proof of general hallucination prevention, or full accessibility certification. The eight rules-only scenario failures remain documented. Browser tests passed against the original verification environment; a browser rerun against the fresh backend environment remains pending.

### Run the test suites

Run Python tests from the activated environment:

```bash
python -m pytest -o addopts='' -q
```

Browser tests modify the selected workspace. Start a dedicated synthetic server rather than testing against personal data; stop any existing service on port 8000 first:

```bash
python -m coach.cli --out out/browser-tests serve --demo --port 8000
```

Run the browser suite in another terminal:

```bash
npm --prefix frontend run test:e2e
```

Playwright uses installed Microsoft Edge on Windows and Chromium on other platforms. On macOS or Linux, run `npx playwright install chromium` from `frontend/` before the first browser test. Set `PLAYWRIGHT_CHANNEL` to use another installed compatible channel.

### Reproduce the evaluations

Run heavyweight workloads serially on memory-constrained machines. Do not overlap pytest, browser planning tests, scenario evaluation, or simulation.

Build the retrieval index and run the scenario evaluation:

```bash
python -m coach.cli index
python -m coach.cli --out out/release-eval eval --seed 7 --end 2026-03-01
```

The evaluation command defaults to the offline simulator. For judge calibration, pass `--judge --calibrate data/judge/labels.yaml,data/judge/labels_holdout.yaml`.

Run the full-arm synthetic season:

```bash
python -m coach.cli --out out/release-sim sim --weeks 12 --arms full
```

The simulation defaults to the `exact` adherence policy, seed 7, and a March 1, 2026 start. Generated reports stay under the ignored `out/` directory. Release summaries and selected synthetic screenshots remain in `docs/`.

## Command-line workflows

The original command-line interface remains available alongside the web application. Generate a synthetic history, plan a day, replay it, and produce a weekly report:

```bash
python -m coach.cli ingest --synthetic --weeks 12 --seed 7 --end 2026-03-01
python -m coach.cli index
python -m coach.cli plan --day 2026-03-01 --arm full --provider sim
python -m coach.cli replay --day 2026-03-01
python -m coach.cli report --week 2026-02-23 --arm full --provider sim
```

Unlike a web draft, an explicit command-line `plan` commits a passing plan directly. Command-line replay reruns the harness from cached responses. Web replay returns the recorded validated result and verifies its canonical plan hash; it does not recompute the harness.

## Repository structure

Source code, authored test data, and selected demo assets live alongside reproducible evaluation tools.

```text
coach/
  agents/          Typed training, nutrition, and recovery proposals
  features/        Readiness, sleep, load, and calendar features
  harness/         Orchestration, providers, budgets, tools, and traces
  ingest/          Source adapters and normalization
  retrieve/        Hybrid retrieval and evidence indexing
  rules/           Constraint catalog, validation, and repairs
  eval/            Scenarios, judge calibration, and simulation
  schema/          Typed domain contracts
  store/           SQLite storage and migrations
  api.py           Local HTTP and SSE endpoints
  web_*.py         Interactive contracts, runtime, data, and persistence
frontend/          React application and Playwright journeys
data/              Authored corpus, synthetic fixtures, and benchmarks
docs/              Architecture, release report, screenshots, and demos
scripts/           Evaluation and measurement utilities
tests/             Python regression and security tests
```

Keep imported health data, backups, credentials, virtual environments, and runtime artifacts out of Git. The ignore rules cover runtime output, common secrets, local imports/exports/backups, caches, dependencies, and build results. They do not inspect file contents; review the staged diff before publishing.

### Packaging

The editable source checkout is the supported setup. A wheel includes Python code, SQL, and rule YAML, but not the external corpus or frontend assets. Wheel-only installations must supply `COACH_DATA` and `COACH_FRONTEND`.

The multi-stage Dockerfile builds the frontend and uses a non-root Python runtime. Its default command runs a synthetic command-line plan. Docker execution remains unverified; the web server still binds to loopback inside a container.

## Privacy and supported scope

Coach is a single-user local prototype. Review these constraints before using anything beyond synthetic data:

- **Local storage is not encrypted.** SQLite, snapshots, conversations, and backups can contain sensitive information. Protect the OS account and filesystem; avoid shared or cloud-synced storage.
- **Symptom handling is lexical.** It can miss unfamiliar wording and flag negated or hypothetical phrases. It is not medical triage or emergency monitoring.
- **Imports are fixture-tested.** Real-device export compatibility and clinical applicability have not received independent review.
- **Retention is selective.** It removes expired import previews and unlinked terminal runs, not accepted history or primary records. Explicit deletion does not erase exported copies elsewhere or guarantee secure disk erasure.
- **Historical context can change.** Backfilled records invalidate affected drafts. The database does not preserve a complete import-time history; some legacy calculations use local wall-clock arithmetic across daylight-saving changes.
- **Evaluation has limited scope.** Hashed n-grams are lexical features, not learned embeddings. Authored scenarios and synthetic physiology cannot establish real-world effectiveness.
- **External integrations need verification.** Hosted compatibility, billing, latency, and live search remain unverified. Public hosting, independent audits, and full assistive-technology testing are outside the verified release scope.

## Project documentation

Use these references for implementation details and recorded evidence:

- [Interactive release report](docs/interactive-release.md): API contracts, event schema, provenance, threat model, runbook, measurements, and unresolved review requirements
- [Architecture and design](docs/design.md): core planning pipeline and original engineering decisions
- [Simulation tuning log](docs/tuning-log.md): historical experiments and calibration notes

## License

Licensed under the [MIT License](LICENSE).
