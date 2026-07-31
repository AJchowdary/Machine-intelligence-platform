# 4 · The Architecture

*How the code is organised and why. Enough to answer any "how did you build it"
question.*

---

## The one-sentence version

> Three layers: deterministic computation produces every number, a fixed tool
> layer exposes them, and the dashboard and copilot both read that same layer —
> so they can't disagree.

---

## The three layers

```
┌─────────────────────────────────────────────────┐
│  INTERPRETATION                                 │
│  Streamlit charts  ·  LLM copilot               │
│  Renders numbers. Never computes them.          │
├─────────────────────────────────────────────────┤
│  TOOL LAYER  —  core/tools.py                   │
│  12 functions returning JSON.                   │
│  The ONLY route to the data.                    │
├─────────────────────────────────────────────────┤
│  COMPUTATION                                    │
│  SQL · pandas · scikit-learn · SHAP             │
│  Every number originates here.                  │
└─────────────────────────────────────────────────┘
```

**Why this matters:** the classic way an LLM demo collapses is the model
confidently stating a figure the chart next to it contradicts. Better prompting
doesn't fix that. Not letting the model produce numbers does.

`verify.py` asserts it — it checks that the tool's top-risk line and probability
match the chart's, to two decimal places.

---

## The pipeline

```
data/plant.db  (SQLite)
      │
      ▼
┌──────────────────┐
│ 1. DATA QUALITY  │  7 checks. CAN HALT EVERYTHING.
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 2. DIAGNOSTICS   │  KPIs, fault Pareto, MTTR, chatter
└────────┬─────────┘
         ▼
┌──────────────────┐
│ 3. PREDICTION    │  Trains 3 models, scores 12 lines,
└────────┬─────────┘  mines precursor lead times
         ▼
┌──────────────────┐
│ 4. ROOT CAUSE    │  SHAP → component → SAP codes
└────────┬─────────┘  + physical plausibility check
         ▼
┌──────────────────┐
│ 5. PLANNER       │  Cost model → SAP PM notification
└────────┬─────────┘
         ▼
   core/tools.py → UI + Copilot
```

Runtime: about one second.

**The order isn't arbitrary.** Each agent consumes the previous one's output.
Data Quality is first because scoring unvalidated data produces plausible numbers
that are wrong — worse than producing nothing.

---

## What an "agent" is here

A Python class with a `run()` method. Not magic, and not an LLM.

```python
class DiagnosticsAgent:
    name = "Diagnostics"

    def __init__(self, profile):
        self.profile = profile

    def run(self, telemetry, faults, lines) -> DiagnosticsResult:
        ...
```

Each agent:

- has one clear responsibility
- takes data in, returns a structured result
- can be run and tested on its own (`python agents/diagnostics.py`)

**The LLM is not inside any of them.** It sits on top, choosing which tools to
call and writing prose around the results.

> If asked "are these really agents?": *"They're specialised components with a
> shared interface and an orchestrator that sequences them and handles failure.
> I deliberately kept the LLM out of the computation — the moment a language
> model does arithmetic, you lose the guarantee that the chat matches the chart."*

That's a stronger answer than claiming something more elaborate.

---

## The tool layer

Twelve functions. Each returns JSON-serialisable data.

```
get_fleet_kpis()          get_fault_pareto(n)
get_top_risks(n)          get_lead_times()
explain_line(func_loc)    get_chattering_codes()
get_notification(loc)     compare_plants()
get_alert_budget(t)       get_model_performance()
get_data_quality()        get_data_provenance()
```

Each also has a description the language model reads:

```python
{"name": "explain_line",
 "description": "Why one specific line is at risk: sensor drivers,
                 physical check, confidence, SAP codes.",
 "parameters": {"func_loc": {"type": "string"}}}
```

### How a copilot question flows

```
"Why is L04 at risk?"
   │
   ▼  model reads the 12 descriptions, picks one
call explain_line(func_loc="L04")
   │
   ▼  REAL Python runs. SHAP, lookups, physics check.
{"failure_probability_pct": 16.7,
 "predicted_mode": "Cooling loss / bubble instability",
 "drivers": [...], "caveat": "SHAP shows attribution..."}
   │
   ▼  model writes prose around the JSON
"L04 is at 16.7% risk, driven by melt differential at 7.6 K..."
```

**The model never touches the database and never executes code.** It can only
name a function from a fixed list.

### Why not text-to-SQL

Letting a language model write queries against plant data is a correctness and
security problem you'd have to defend. Fixed parameterised functions are neither.

> *"I chose a fixed tool surface over text-to-SQL. Being able to say why is worth
> more than the feature."*

---

## Working without an API key

Two paths, same functions:

```
              question
                 │
        ┌────────┴────────┐
        │                 │
   API key?           no key
        │                 │
   LLM picks         keyword router
   the tool          picks the tool
        │                 │
        └────────┬────────┘
                 ▼
          SAME 12 FUNCTIONS
                 │
        ┌────────┴────────┐
   LLM writes        template fills
   prose             the sentence
```

**Identical numbers, different prose.** A dead network degrades the writing, not
the answer.

> *"It works with no API key at all. The intelligence is in the code — the
> language model is a writing layer."*

---

## The machine profile

`machine_profiles/extrusion_line.yaml` — the only asset-specific knowledge in the
system.

Contains: tag mapping, derived-feature formulas, failure taxonomy, component
mapping, SAP damage/cause codes, fault code catalogue, nuisance alarm rates,
precursor relationships, plant hierarchy, cost model, risk tiers, tool life.

Nothing in the Python hardcodes a sensor name, a failure mode, or a SAP code.

**Onboarding a different machine type** = copy the YAML, remap the tags. The
pipeline is unchanged.

> *"That's the answer to 100+ facilities from acquisitions. A new asset class is
> a config file, not a rewrite. This file is the only thing that changes."*
>
> Then open it on screen.

### What *is* hardcoded — the honest version

About 20 named constants, all commented:

```python
PSI_SIGNIFICANT = 0.25       # standard drift threshold from credit risk
LEAD_WINDOW_HOURS = 8        # precursor lookahead
MIN_PRECURSOR_SUPPORT = 20   # minimum evidence before a claim
STUCK_SENSOR_THRESHOLD = 0.30
RANDOM_STATE = 42            # reproducibility
```

These are statistical tuning parameters, not domain facts.

> *"Machine knowledge is in config. What's in code is tuning constants, each
> named and commented. I audited this and moved one value — the tool-life
> midpoint — out of Python and into the profile, because it was domain knowledge
> in the wrong place."*

Admitting you found and fixed a leak is stronger than claiming perfection.

---

## The database

SQLite, three tables:

```
dim_line          one row per machine (SAP functional location)
fact_telemetry    continuous sensor readings on a timestamp
fact_fault_event  discrete fault codes with durations
```

**Why the split matters:** continuous telemetry and discrete events are
genuinely different data types requiring different analytics. Conflating them is
a common mistake. Sensors get trend analysis and modelling; fault codes get
Pareto, MTTR and sequence mining.

**Why SQLite:** because Novolex's real data will be SQL in a cloud database, so
the demo should query a database too. `core/db.py` is the only file that knows
which engine — swap the connection string for Azure SQL, Snowflake or HANA and
nothing above it changes.

---

## Failure handling

Things that could go wrong, and what happens:

| Failure | Behaviour |
|---|---|
| Bad data uploaded | Data Quality halts the pipeline, explains why |
| Wrong CSV columns | Rejected at ingest, naming the missing columns |
| XGBoost won't load | Falls back to scikit-learn, states which is running |
| SHAP unavailable | Falls back to feature importance |
| No API key | Copilot uses keyword routing |
| LLM call fails | Falls back to routing, notes it in the answer |
| Real dataset missing | Uses reconstruction, labels it in the UI |

**Every dependency has a fallback.** Nothing in the demo can hard-fail.

> *"Every dependency degrades rather than breaks. I've watched too many demos die
> on a missing package."*

---

## Verification

`verify.py` — 44 checks, run with `python verify.py`.

It asserts the things that would be embarrassing live:

- tool outputs match chart values exactly
- metrics don't overclaim (a warning fires if scores look *too* good — that's a
  leakage smell)
- the copilot declines out-of-scope questions
- every chart renders against real pipeline output
- the learning loop's feedback isn't degenerate
- the causation caveat is present

> *"There's a verification script. 44 checks. It catches contradictions between
> the chat and the charts, and warns me if the metrics look suspiciously good."*

---

## Bugs I caught while building

Worth having ready — being able to name real bugs you found is more credible
than claiming a clean build.

| Bug | Symptom | Fix |
|---|---|---|
| **Lead-time false positive** | Every code looked 56% predictive | Compared against a 25% base rate; 10 of 13 rejected |
| **Leakage in the learning loop** | Recall and precision both hit 1.000 | Train on the past, evaluate on the unseen next window |
| **Degenerate feedback** | 70 confirmed vs 1 false alarm | Feedback per alert, not per machine |
| **Broken availability** | Showed 0% | Fault events were over-subscribing the timeline |
| **Incoherent planner** | Drafted notifications, then said don't act | Planned work doesn't cost full production downtime |
| **XGBoost crash** | Installed fine, crashed at runtime | Catch any import failure, not just `ImportError` |
| **Circular import** | App wouldn't start | Package name collided with Streamlit's script module |

---

## If this went to production

| Now | Production |
|---|---|
| SQLite | Azure SQL / Snowflake / HANA |
| Streamlit | FastAPI + React |
| Model in-process | Versioned model service |
| In-memory state | Redis / Postgres |
| CSV upload | Streaming ingest from a historian |
| `verify.py` | CI with proper test coverage |
| No auth | SSO + role-based access |

The layering survives all of it. Only the edges change.

---

**Next:** `05_DEMO_SCRIPT.md` — the seven-minute run.
