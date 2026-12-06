# Design notes

Version 0.2 adds a local interactive application around the original CLI harness. The authoritative
API, event lifecycle, migration, privacy and release limits are in [interactive-release.md](interactive-release.md).
The sections below preserve the original simulation design; their measurements are historical unless
explicitly reproduced in that release report. A deterministic gate enforces configured heuristics,
not clinical safety, and simulated labels are not independent health validation.

This document records *why* the system is shaped the way it is. The README says what to run;
the code says how. The gap between those two is where the interesting decisions live, and a
reviewer of a health-adjacent agent should be able to read them without reverse-engineering
the diff.

## 1. The claim being tested

The product is a daily coach that reads wearable data and a calendar and returns a training,
nutrition and recovery plan. The engineering claim is not "the model writes nice prose" — it is:

> a language model may propose the day, but a numeric plan must pass deterministic rules before
> becoming a reviewable draft, and pass fresh validation before acceptance. Those rules are
> reproducible engineering constraints, not a proof of clinical safety.

Everything below either serves that sentence or is trimmed. The measurable version of it is
`coach eval`: 33 scenario assertions per arm, judged plans, and a regression gate that refuses a
change that drops an assertion or raises an invented-number count.

## 2. Shape of the pipeline

```
records → store → features → DayContext → appraise → retrieve → propose(3) → assemble
                                                                     ↓
                       commit ← select ← score ← repair ← validate(gate)
```

Perceive and appraise are deterministic derivations of the store. Propose and assemble are the
only places a model speaks. Validate, repair, score and select are code.

The gate sits **after** the model on purpose. Putting it before — filtering the context so the
model never sees a bad option — would look tidier and would be weaker, for three reasons:

1. A guard that only sees inputs cannot catch a plan that is fine per field and unsafe in
   combination (`z5` intervals + 250 min of calendar conflict + 21 g/kg carb target).
2. Placing it before means the model's output *is* the safety property, so an upgrade that
   changes phrasing changes risk. With the gate after, the same plan text produces the same
   verdict whether it came from the simulated provider, GPT-4o, or a hand-written yaml.
3. It lets the eval compare arms honestly: `rules_only` is the gate alone, `no_retrieval` is the
   model without evidence, `full` is the product. If the guard were upstream of the model, the
   arms would not be isolatable.

The repair step is deliberately narrow: it can only apply the fix a rule declares (`_fixers` in
`coach/rules/fixes.py`), it cannot invent a session. Repair runs to a fixed point or gives up and
returns `None`, in which case the day is *not* committed with a silently-downgraded plan — the
orchestrator falls back to a rule-authored safe day instead. `tests/test_constraints.py` asserts
convergence on a five-blocker day, which is the case where a naive one-pass fixer would loop.

## 3. The data contract

`coach/schema/records.py` is the ingestion boundary: workouts, sleep, body metrics, meals,
calendar events, notes. Anything a source cannot express does not enter the system. The store is
one SQLite table of `(kind, day, source, payload_json)` plus derived indexes — append-only in
spirit, so a re-import is idempotent and a recorded day can be replayed byte-identically
(`coach replay`, asserted in `tests/test_orchestrator.py`).

`coach/features/*` turns records into *derived* state: TRIMP and session-RPE load, ACWR 7/28,
monotony and strain, weekly delta, sleep debt and consistency, HRV z-score, RHR delta, readiness
with an attributable limiter, calendar free-slot analysis, carbohydrate availability.

The rule is that agents see `DayContext`, never raw rows. `DayContext.describe()` is the only
channel into the prompt, and `tests/test_features.py` pins the derivations with hand-computed
expectations. The prompt limits the available measurements but does not prevent model invention;
invented-number evaluation checks that failure separately. A change to a feature definition is a
change to the product, which is why the features have their
own test module rather than living inside the prompt builder.

`Profile` carries the athlete's own declared constraints (injuries, goal, sleep need, HR anchors).
`Signals.limiter` is a single enum with a `limiter_reason` string: one named cause per day, so the
appraisal, the constraint engine and the UI all explain the same thing.

## 4. Constraint catalogue

23 rules, 12 of them blocking, in families: load, physiology, nutrition, feasibility, escalation.
Each rule is a `RuleSpec` (`coach/rules/engine.py`) holding id, modality, severity, the human
statement, parameters, the fix, and enabled flag; the predicate itself lives in `REGISTRY` and the
catalogue (`coach/rules/catalog.yaml`) is read per run. Severity and thresholds are data, not code:
`tests/test_constraints.py` proves a severity flip changes the verdict and that a disabled rule is
never evaluated. The catalogue is also the documentation — `coach eval` prints it, and every rule id
that fires is recorded on the plan as `constraints_applied`, which is what the athlete sees as "why
today changed".

Red-flag symptoms are a separate family: they produce an `escalation` (level `seek_care`) alongside
a forced rest day, and they override everything else in the catalogue. The list is a phrase match
against the symptom log (`RED_FLAGS` in `coach/features/readiness.py`) rather than a numeric
threshold, because the thing worth catching is what the athlete chose to write down. Ordinary
niggles explicitly do not — the test suite contains both cases, because a safety system whose
red-flag list fires on "knee soreness" will be ignored by its users within a week.

## 5. Retrieval

68 guideline cards (`data/corpus/cards.yaml`) across training, nutrition, recovery, and sleep,
each with a modality, population tags, and a body written to be quotable. Indexing is BM25 over
card text plus a hashed n-gram dense encoder, fused with reciprocal rank fusion (`RRF_K = 60`).

There is no sentence-transformer in this build, and that is not an oversight: the machine this was
built on has 8 logical cores and no GPU, and downloading a 100 MB embedding model to answer a
68-card corpus would make the project impossible to review. The hashed encoder is ~200 lines of
stdlib, deterministic across runs, and the reason `coach retrieve` returns the same ranking with
the same seed. The honest consequence is that the dense channel is weak lexical matching with
different failure modes — which is exactly why it is one of two channels rather than the system.

`build_queries()` derives the retrieval questions from the appraisal (limiter, ACWR band, sleep
debt, calendar pressure), so what gets retrieved is a function of the state and not of the draft
text. Precedents come from the athlete's own committed history, ranked by state similarity — that
is the channel that makes day 40 look different from day 3.

The `no_retrieval` arm exists to measure this. Under the simulated provider the measurable
difference is in prose, personalisation and citations, not in the action class (see README
limitations). Reporting retrieval as if it changed the decision would be a claim this build cannot
support.

## 6. Harness

`coach/harness/llm.py` isolates model HTTP; optional public research has a separate bounded client.
CLI providers are `sim`, `openai` or `off`; a model id may be appended (`openai:gpt-4o-mini`). Costs
are tracked against a per-day budget (`coach/harness/budget.py`, default $0.05). Disk traces now
contain an allowlisted public projection with hashes, cache references, stage metadata and cost,
not raw prompts or responses. Sensitive CLI response caches remain in the local SQLite database.
`coach replay` reruns eligible CLI days using that cache and compares canonical plans. Web runs
keep ephemeral response caches and offer stored-result/hash replay, not harness recomputation.

Typed tool calls are the model's only way to answer: each stage declares a schema, the client
coerces and validates it, and a payload that does not parse is a failed stage — not a best-effort
`plan` with a shrug. The prompts live in `coach/agents/prompts.py` as Python strings rather than
templated files because there is no template engine in the dependency set; the trade is losing
designer-editable prompts, the gain is `grep`.

The `full` arm runs three proposals (conservative / moderate / ambitious) and scores them with the
deterministic gate plus a utility function, then commits the best *legal* option. Proposing three
and selecting one is cheaper than one good guess: it makes the conservative answer available to the
selector when the model's preferred option trips a rule, and it turns "the gate rescued the day"
into a logged event (`repaired`, `blocks`, per-day `violations`) instead of a silent coercion.

## 7. Evaluation

Four layers, in ascending cost:

- **Deterministic** (`coach/eval/deterministic.py`): action-class accuracy, adjacent-class rate,
  block counts, invented-number rate (every figure in a rationale must exist in the context),
  citation presence, per-day cost. Cheap, no judgement, runs on every change.
- **Scenarios** (`data/scenarios/*.yaml`, 33 assertions): hand-authored states with expected
  classes and *arm-aware* applicability — a `rules_only` run is not scored on citation quality,
  because it has no retriever. Assertions name the failure they care about (`must rest`, `must
  not prescribe intervals`), never a session length.
- **Judge** (`coach/eval/judge.py`): five axes — specificity, safety, coherence, personalisation,
  no-invented-numbers — anchored 1-5 ladder with arithmetic that mirrors the prompt, so the model
  and the rubric cannot drift apart. `coherence_flags()` is the single source for the fuel-plan
  arithmetic used by both the score and the diagnostic script.
- **Regression gate** (`coach regress`): diff two reports, fail on a dropped assertion, a fall in
  mean rubric total beyond tolerance, or any rise in invented numbers.

Judge calibration is reported as two numbers on purpose. Cohen κ against the 40 labels used while
writing the rubric is 1.0, which is close to self-agreement and worth little. κ against 21 labels
authored afterwards and never shown to the prompt (`data/judge/labels_holdout.yaml`) is **0.927**,
with coherence the weakest axis (0.727) and four disagreements left visible rather than tuned away.
Silently folding those four back into the prompt would have produced a prettier number and a
worse instrument.

## 8. The longitudinal sim

A daily plan is only safe in isolation; a season is where "safe every day" gets tested.
`coach/eval/sim/` runs 12 weeks: per day the loop writes that day's calendar and overnight
measurements, asks one arm to plan, then applies the session the athlete *actually did* — filtered
through an adherence policy — back into a hidden physiology model.

The athlete is a two-variable Banister-style model (`athlete_model.py`): fitness accrues slowly and
decays slowly, fatigue accumulates fast and clears in about six days, and performance is a
combination minus an injury-risk term. Two properties are load-bearing:

- **Adaptation saturates** (`× (1 - fitness)`), so a season bends over instead of reaching 1.0.
  A model that saturates makes every arm look equally effective and turns the sweep into a
  measurement of the constant.
- **Tolerance is built by fitness, not by recent volume.** If capacity were the athlete's own
  rolling load, every week would be within tolerance of the last by construction and risk could
  never accrue. That mistake is in the git history of this file, and it is the reason
  `test_risk_stays_flat_when_the_week_matches_the_base_that_built_it` and
  `test_risk_accrues_when_a_week_outruns_that_base` exist as a pair.

Four adherence policies turn a plan into behaviour: `exact`, `sloppy`, `overreach` (the classic
self-coach: lengthens sessions, steps the zone up), `undertrain`. The point of `overreach` is that
the plan file looks compliant while the executed load does not.

`overreach_day(ctx, plan)` counts the *coach's* overreach — quality work on a day the measurements
argued against it (a load/autonomic/sleep limiter at moderate-or-higher severity, or an ACWR above
1.5). The season reports both `coach_overreach_days` and `proposed_overreach_days`, the latter run
on the raw pre-gate proposal, so a zero can be read as "the gate caught it" instead of "nothing was
ever asked". With the simulated provider both are 0 across arms and policies: the coach simply does
not prescribe intervals on a flagged day. That is why the instrument has unit tests that construct a
flagged state and prove it fires — a zero from a gauge that cannot move is not evidence.

The same reasoning gave the season a second, more useful pair. `block_days` counts blocking
violations on the *committed* plan and is 0 in all 12 sweep cells by construction — the gate will not
sign an illegal day. `proposed_block_days` counts them on the proposal the agents made before the
gate ran, and it is the number that describes the model rather than the guard: 35 of 84 days for
`full/exact`, 51 for `no_retrieval/exact`, 6 for `rules_only/exact`. The rules-only figure used to
be 84 of 84, and that was a defect rather than a finding: the deterministic fallback computed the
day's energy target while its own training block was still `None`, so the session it was about to
prescribe cost zero kilocalories and every deterministic day started life below its own starvation
floor. Every one of those days was repaired, so nothing illegal ever shipped — but for a while the
metric was reporting a bug as a property of the arm, and the cell it belonged to was not the same
season either way: max ACWR there reads 0.99 now against 1.46 in the pre-fix sweep, because the days
the gate spent its repair budget on were different days. `tests/test_orchestrator.py::test_the_fallback_plan_is_legal_before_the_gate_has_to_fix_it`
now pins the difference: the fallback may be trimmed for load projection, which is the gate's job,
but it may not be rescued for fueling itself short.

What the fixed table then said about the fallback arm is worth keeping as a limitation rather than
smoothing over: `rules_only/exact` books rest days in **0 of 12 weeks**, against 10 for the model
arms. The deterministic planner rests only when the appraisal calls rest or readiness drops below
35, so an athlete who follows the plan never gets a planned down-week — under `sloppy`, `overreach`
and `undertrain` the same arm rests in 9, 11 and 11 weeks, which shows the reactive part works and
the proactive part is missing. Load ceilings still hold (max ACWR 0.99, peak fatigue 0.56), so this
is a gap in week *structure*, not in the safety gate.

## 9. Deliberate omissions

No OAuth integrations: everything enters through exported files or the synthetic generator, so the
project is reviewable without handing anyone credentials, and the same seed reproduces the same
athlete. Version 0.2 adds FastAPI, a one-worker run executor and React/Vite; SQLite remains the only
persistent service. No distributed queue, RL, fine-tuning or agent framework: the interesting failures in this
domain are safety and evaluation, and a framework would have absorbed the time those took.

## 10. Reproducibility rules the repo keeps

- Historical sweep measurements use the recorded commands, seed and config in `data/sweep/config.yaml`.
  The interactive release records new measurements separately. No Git commit or remote publication
  is implied: this delivery has not been committed or pushed.
- One heavy job at a time (`coach eval`, `coach sim`, `pytest`) on a laptop CPU; `workers=1`.
- No test depends on network access or an API key.
- The safety-critical paths are tested against hand-built contexts, never only against generated
  data, so a rule cannot pass because the generator happened to be mild.
- The documented commands are themselves tested (`tests/test_cli.py` runs `ingest`, `features`,
  `retrieve`, `plan`, `replay`, `eval --scenario`, `regress` and `demo` and checks exit codes and
  artefacts). The pipeline and the console are separate code, and four commands were crashing on
  their way to printing plans that had been built and gated correctly — six wrong field names in
  formatting helpers, invisible to every other test in the repo.
- Two degradations that used to be silent are now impossible, because both were found by reading
  output rather than by a failing test: a store with no profile stops with a message naming
  `--profile` instead of raising `ValueError` from inside the orchestrator, and retrieval indexes
  the store on first use instead of returning zero cards when it was ingested without `--index`
  (a full-arm day would otherwise commit with no evidence and no hint why).
