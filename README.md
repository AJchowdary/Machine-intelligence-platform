# Extrusion Line Intelligence

A machine-intelligence layer over a blown film extrusion plant. It scores every
line's failure risk, identifies the implicated component, drafts a maintenance
notification ready for SAP PM, and answers questions in plain English — grounded
in the data rather than guessed at.

Built as a demonstration for Novolex.

---

## Run it

```bash
./run.sh
```

Creates an isolated virtual environment, installs dependencies, builds the plant
database, and opens the app at `http://localhost:8501`. Re-running skips whatever
is already done.

**First run takes a few minutes** (scikit-learn, xgboost and shap are large).
After that it starts in seconds.

<details>
<summary>Manual setup</summary>

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export PLANT_DB=/tmp/plant.db      # keep SQLite off cloud-synced folders
python -m core.db                  # build the database, once
python -m streamlit run app/app.py
```
</details>

### Optional

| | |
|---|---|
| **Real dataset** | Download [AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) into `data/`, delete the database, re-run. Without it a spec-based reconstruction is used and labelled as such. |
| **Natural-language copilot** | Create `.env` with `OPENAI_API_KEY=...` or `ANTHROPIC_API_KEY=...`. Without a key the copilot still answers — via keyword routing over the same tools. |
| **XGBoost** | `brew install libomp` on macOS. Without it, scikit-learn's histogram gradient boosting is substituted automatically. |

---

## What it does

**Fleet** — 12 extrusion lines across 3 plants, ranked by failure risk.

**Line detail** — sensor history with anomalies and failures marked, screw wear
against its service window, and the SHAP drivers behind the risk score.

**Alerts & actions** — a live threshold slider trading alert volume against
precision, and a draft SAP PM notification for each line above the threshold.

**Fault analytics** — which fault codes actually cost downtime (ranked by minutes,
not by how often they fire), and which alarm codes genuinely precede a stop.

**Learning loop** — drift detection, feedback-weighted retraining and
champion-challenger promotion, demonstrated on replayed time.

**Data quality** — the validation that runs before anything is scored, and the
model's honest metrics.

**Copilot** — ask questions; answers come from the same functions that produced
every chart.

---

## Architecture

```
   data/plant.db  (SQLite → swap for Azure SQL / Snowflake / HANA)
          │
   core/db.py            connection + parameterised queries
          │
   ┌──────┴───────────────────────────────────────┐
   │              ORCHESTRATOR                    │
   │  core/orchestrator.py                        │
   │                                              │
   │  Data Quality ─► Diagnostics ─► Prediction   │
   │        │              │             │        │
   │        │              │             ▼        │
   │        │              │        Root Cause    │
   │        │              │             │        │
   │        └──────────────┴─────────────┼────────┤
   │                                     ▼        │
   │                          Maintenance Planner │
   └──────────────────┬───────────────────────────┘
                      ▼
                core/tools.py     ◄── single source of truth
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
   Streamlit UI                  Copilot
   (viz/charts.py)          (agents/copilot.py)
```

**The load-bearing decision:** the dashboard and the copilot both read
`core/tools.py`. A number in the chat cannot contradict a number in a chart,
because they are the same value.

---

## Design decisions worth knowing

**Accuracy is never reported.** Failures are ~4.7% of observations, so a model
predicting "no failure" every time scores 95.3% accuracy and catches nothing.
Precision, recall, ROC-AUC and PR-AUC only.

**The threshold is not 0.5.** It is chosen to minimise expected cost. Missing a
failure costs roughly 24× an unnecessary inspection, so the optimum sits far
below the default — and that arithmetic, not intuition, is what justifies tuning
for recall.

**Machine knowledge lives in config.** `machine_profiles/extrusion_line.yaml`
holds every asset-specific fact: tag mapping, failure taxonomy, SAP damage and
cause codes, thresholds, cost model. A different asset class is a new YAML file,
not a code change.

**The LLM never does arithmetic.** It selects tools and describes what comes
back. It cannot query the database or execute code.

**Nuisance alarms are modelled deliberately.** 97% of alerts are noise
accounting for ~15% of downtime — reproducing the documented industry reality
that plants receive thousands of alerts weekly with a few percent actionable.
Without that layer, the Pareto and chatter analysis would have nothing to find.

**Precursors are tested against a base rate.** Ten of thirteen alarm codes look
predictive until compared with how often a stop follows any random moment. They
are reported as rejected.

---

## Layout

```
machine_profiles/     asset config — the only machine-specific knowledge
core/
  profile.py          config loader and validation
  db.py               SQLite ingest and queries
  model.py            classifiers, anomaly detection, threshold economics
  orchestrator.py     agent sequencing
  tools.py            the shared tool layer
agents/
  data_quality.py     validation; can halt the pipeline
  diagnostics.py      KPIs, fault Pareto, MTTR, chatter
  prediction.py       fleet scoring, precursor lead-time mining
  root_cause.py       SHAP attribution → component → SAP codes
  planner.py          cost model, alert budget, SAP notification drafting
  copilot.py          grounded question answering
learning/
  drift.py            PSI and KS drift detection
  loop.py             feedback, retraining, champion-challenger, replay
llm/provider.py       OpenAI / Anthropic / Ollama / no-key fallback
viz/charts.py         Plotly figures
app/app.py            Streamlit interface
verify.py             44 end-to-end checks
```

---

## Verification

```bash
python verify.py
```

Asserts the things that would be embarrassing to get wrong live: that tool
outputs match chart values, that metrics don't overclaim, that the copilot
declines out-of-scope questions, that every chart renders, that the learning
loop's feedback isn't degenerate.

---

## Data

Public **AI4I 2020 Predictive Maintenance Dataset** (UCI, CC BY 4.0).

Sensor values and failure labels are real. The extrusion framing, plant
hierarchy, fault codes and SAP mapping are an analytical translation, built so
the workflow matches how this would actually be used. See `LIMITATIONS.md`.
