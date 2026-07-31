# Build Plan — Extrusion Line Intelligence Agent

**Purpose:** demonstrate to one person at Novolex that I'm a credible candidate for the AI team.
**Format:** ~10 minutes, laptop or screen share.
**Timeline:** 5 days.
**Status:** plan final — building.

---

## 1. The pitch

> Upload machine data, click Analyze, and a team of agents profiles it, scores
> every line's failure risk, identifies the implicated component, and drafts a
> maintenance notification ready for SAP PM — then answers follow-up questions
> in plain English, grounded in the data.

---

## 2. Company research — what shapes this build

| Finding | Consequence for the demo |
|---|---|
| **SAP S/4HANA is Novolex's digital core** (TCS-led consolidation of legacy ERPs) | Output a **draft SAP PM maintenance notification**, not just a risk score |
| **SAP PM module** holds equipment, functional locations, notifications, work orders | Use SAP functional-location IDs; map root causes to damage/cause codes |
| **Grew by acquisition — 100+ facilities, heterogeneous systems** | Config-driven **machine profiles**, so a new asset class is YAML not a rewrite |
| **3 extrusion facilities, 6 converting facilities; blown film core process** | Frame everything as a blown film extrusion line |
| **SQF-certified, zero-defect culture** | Quality and traceability framing alongside uptime |
| **Their real data: PLC tags + error codes in cloud SQL** | Load into SQLite; analyze fault codes as a first-class data type |

**Industry research that shaped the differentiators:**

- Platforms win on **closed-loop action**, not detection accuracy → the SAP notification draft
- **Alert fatigue** is the top failure mode (~2,000 alerts/week, ~3% actionable) → the alert-budget slider
- **~80% of industrial AI never leaves pilot**; Gartner puts 85% of failures on data quality → the Data Quality agent
- **Unified Namespace / ISA-95** is the dominant architecture pattern → hierarchy and architecture slide

---

## 3. The agent brain

```
                    ORCHESTRATOR
                         │
   ┌──────────┬──────────┼──────────┬───────────┬──────────┐
   ▼          ▼          ▼          ▼           ▼          ▼
 Data      Diagnostics Anomaly  Prediction  Root Cause  Maintenance
 Quality                                                 Planner
   │          │          │          │           │          │
   └──────────┴──────────┴────┬─────┴───────────┴──────────┘
                              ▼
                        SYNTHESIS  ──►  executive summary
                              │
                              ▼
                          COPILOT   ──►  follow-up Q&A
```

| Agent | Deterministic core | LLM role |
|---|---|---|
| **Data Quality** | Schema validation, null/range/drift checks | Explain issues, judge fitness to proceed |
| **Diagnostics** | KPIs, fleet rollup, fault Pareto by downtime minutes | Narrate what stands out |
| **Anomaly** | Isolation Forest | Characterize the abnormal pattern |
| **Prediction** | XGBoost risk + failure mode, fault-code lead time | Frame urgency |
| **Root Cause** | SHAP attribution → component → SAP damage/cause code | Explain the causal story, flag uncertainty |
| **Maintenance Planner** | Cost model, priority, break-even threshold | Draft the SAP PM notification text |
| **Synthesis** | — | Write the executive summary from all agent outputs |
| **Copilot** | Fixed parameterized tools | Route questions, interpret results |

### Non-negotiable design principle

**Numbers come from deterministic code. The LLM routes, interprets, and writes — it never does arithmetic.**

An LLM asked to compute statistics will get them wrong confidently, live, in front of the person you're trying to impress.

### Graceful degradation

With no API key, every agent still runs and the dashboard fully populates — only the narrative summary and copilot fall back to templates. A dead network must not kill the demo.

---

## 4. Data plan

**Source:** AI4I 2020 (UCI) — 10,000 rows, 339 failures (3.4%). Real sensor values, real failure labels.

**Flow:** upload CSV → loaded into SQLite (`data/plant.db`) → agents query it.
Same code path as Azure SQL / Snowflake / HANA — swap the connection string.

### Extrusion mapping

| AI4I column | Extrusion meaning |
|---|---|
| Air temperature [K] | Cooling air at the air ring |
| Process temperature [K] | Melt temperature |
| Rotational speed [rpm] | Extruder screw speed |
| Torque [Nm] | Extruder motor torque — the key film-line health signal |
| Tool wear [min] | Screw / die wear since last service |

### Failure mode → component → SAP codes

| AI4I | Extrusion fault | Component | Fault code | SAP damage | SAP cause |
|---|---|---|---|---|---|
| HDF | Cooling loss → bubble instability | Air ring / chiller | `AIR-RING-LOW-FLOW` | `BLOCKAGE` | `CONTAMINATION` |
| PWF | Drive overload | Motor / drive | `DRIVE-OVERLOAD` | `OVERLOAD` | `PROCESS-DEVIATION` |
| OSF | Screw wear under load | Screw / barrel | `SCREW-TORQUE-HIGH` | `WEAR` | `MECHANICAL-STRESS` |
| TWF | Service interval reached | Screw / die | `TOOL-LIFE-EXCEEDED` | `WEAR` | `NORMAL-SERVICE-LIFE` |
| RNF | Unclassified stop | — | `UNCLASSIFIED-STOP` | `UNKNOWN` | `UNKNOWN` |

### Hierarchy — SAP functional locations over ISA-95

```
NVLX                    Enterprise
 └── NVLX-PLT01         Site
      └── NVLX-PLT01-EXT      Area (extrusion)
           └── NVLX-PLT01-EXT-L03   Line (equipment)
```

3 plants × 4 lines = **12 extrusion lines**, ~833 observations each.

### Schema

```
dim_line          func_loc, plant_id, area, line_name, equipment_id, commissioned
fact_telemetry    ts, func_loc, melt_temp_k, cooling_air_k, screw_rpm,
                  motor_torque_nm, tool_wear_min, product_grade,
                  failure, twf, hdf, pwf, osf, rnf
fact_fault_event  ts, func_loc, fault_code, severity, duration_min, acknowledged
```

Fault events derive from the real failure-mode flags plus a **nuisance alarm layer**
(~15 low-severity codes firing often, meaning nothing) — recreating the documented
"2,000 alerts/week, 3% actionable" reality that makes Pareto and chatter analysis meaningful.

### Honesty statement — said aloud, printed in the UI footer

> *"This is the public AI4I 2020 dataset from UCI. Sensor values and failure labels
> are real. The extrusion framing, plant hierarchy, fault codes and SAP mapping are
> my translation — built so the workflow matches how this would actually be used."*

---

## 5. Machine profiles — the scalability answer

```
machine_profiles/
    extrusion_line.yaml
```

~40 lines holding everything asset-specific: tag mapping, failure taxonomy,
component mapping, derived features, fault catalog, SAP codes, thresholds.
Everything else is generic.

Demo line: *"This file is the only thing that changes when you point it at a
different asset class."* That's the answer to 100+ heterogeneous sites from M&A.

---

## 6. Cost model

Editable in the UI so the viewer can enter Novolex's real numbers mid-demo.

| Input | Default |
|---|---|
| Planned service | $500 |
| Unplanned failure | $12,000 |
| Downtime rate | $3,000/hr |
| Mean repair time | 4 hrs |

Break-even risk = 500 / 12,000 ≈ **4%**. This is what justifies tuning for recall
over precision — arithmetic, not opinion.

---

## 7. Day by day

### Day 1 — Foundation
- [ ] `machine_profiles/extrusion_line.yaml`
- [ ] `core/profile.py` — profile loader
- [ ] `core/db.py` — SQLite build + parameterized queries
- [ ] Ingest AI4I → functional locations, timestamps, extrusion names
- [ ] Generate fault events + nuisance alarm layer
- [ ] `agents/data_quality.py`
- [ ] `core/features.py` — melt delta, specific energy, strain
- [ ] `agents/diagnostics.py` — KPIs, fault Pareto, MTTR, chatter
- [ ] **Verify every number by hand before any UI**

### Day 2 — Intelligence
- [ ] XGBoost classifier, `scale_pos_weight`, cost-tuned threshold
- [ ] Metrics: precision / recall / ROC-AUC / PR-AUC / confusion — **never raw accuracy**
- [ ] Failure-mode multiclass
- [ ] SHAP explainer
- [ ] `agents/anomaly.py` — Isolation Forest
- [ ] `agents/prediction.py` — risk, mode, fault-code lead time
- [ ] `agents/root_cause.py` — SHAP → component → SAP damage/cause code
- [ ] `agents/planner.py` — cost model, alert budget, **draft SAP PM notification**
- [ ] `core/similarity.py`

### Day 3 — Interface
- [ ] Upload → Analyze button → **live agent progress panel**
- [ ] **Fleet** — 12 lines, 3 plants, health tiles, risk distribution
- [ ] **Line Detail** — sensor trends, anomalies, tool-life countdown, fault timeline
- [ ] **Alerts** — ranked risks, notification drafts, alert-budget slider, editable costs
- [ ] **Data Quality** — validation report
- [ ] **Copilot** — shell
- [ ] Plotly throughout, consistent risk-tier colors

### Day 4 — Orchestration + copilot
- [ ] `agents/orchestrator.py` — sequencing, state, progress events
- [ ] `agents/synthesis.py` — executive summary
- [ ] `core/tools.py` — the shared tool layer
- [ ] `llm/provider.py` — OpenAI / Anthropic / Ollama swappable + no-key fallback
- [ ] Tool-calling loop, guardrailed system prompt
- [ ] Test the six copilot questions (§8)

### Day 5 — Continuous learning loop
- [ ] `learning/feedback.py` — capture confirmed / false-alarm verdicts per alert
- [ ] `learning/drift.py` — PSI + KS test against the training baseline
- [ ] `learning/retrain.py` — feedback-weighted retraining
- [ ] `learning/registry.py` — versioned models with metrics history
- [ ] **Champion–challenger gate** — a new model ships only if it beats the incumbent on holdout
- [ ] Per-line threshold auto-tuning from accumulated false-alarm rates
- [ ] Replay harness: feed the data as 30 simulated days
- [ ] Learning-history chart: recall / precision across retrain cycles

**Honesty constraint:** the dataset is static. Never claim it learns from live
data. The claim is *"here is the learning loop, demonstrated by replaying the
data as if it arrived over 30 days"* — real code, replayed time.

**Say out loud in the demo:** if feedback is only collected on alerts that were
raised, the loop never learns about missed failures. That selection bias
silently degrades systems that appear to be improving. Naming it signals
having actually done this.

### Day 6 — Ship
- [ ] Deploy to Streamlit Community Cloud
- [ ] README + screenshots, `LIMITATIONS.md`
- [ ] Architecture slide: PLC → historian → cloud SQL → agents → **SAP PM notification**
      (optionally as a real `.pptx`)
- [ ] Two timed rehearsals

---

## 8. Copilot test questions

1. "Which line needs attention first?"
2. "Why is L03 at risk?"
3. "Which fault codes cost us the most downtime?"
4. "How much warning do we get before a drive overload?"
5. "Compare PLT01 and PLT02"
6. "What was our revenue last quarter?" → **must decline cleanly**

Question 6 is demoed on purpose. A system that knows its limits is the credibility moment.

---

## 9. Demo script (~7 min)

| Time | Beat |
|---|---|
| 0:00 | **Frame** — unplanned downtime on a film line. Then the honesty statement. |
| 0:45 | **Upload + Analyze** — agents run visibly, one by one. |
| 1:30 | **Fleet** — 12 lines, 3 plants, one line red. |
| 2:15 | **Drill in** — torque climbing, tool wear 218 min, anomalies, fault timeline. |
| 3:00 | **The notification** — component, damage code, priority, cost, drafted for SAP PM. |
| 4:00 | **Fault Pareto** — "three codes drive 71% of downtime minutes, and this one gives 24 minutes of warning." |
| 4:45 | **Alert budget** — move the slider live. "14 alerts/week, 71% precision, 2 missed. Where do you want to sit?" |
| 5:30 | **Copilot** — two questions, then the refusal. |
| 6:15 | **Land it** — architecture slide, the YAML profile, and: "the hard part isn't the model, it's joining this to your SAP PM history." |

---

## 10. Q&A prep

| Question | Answer |
|---|---|
| How far ahead does it predict? | Point-in-time risk + fault-code lead time (~24 min). True RUL needs run-to-failure history — which SAP PM orders would give you. |
| How accurate? | Recall-focused metrics; justify with the 4% break-even arithmetic. |
| No failure labels? | Unsupervised anomaly detection first; bootstrap labels from PM notifications. |
| Staying accurate? | Drift monitoring, scheduled retrain, technician feedback at notification closure. |
| Would it work on our data? | Yes above the connection layer. New asset class = a new YAML profile. |
| Why not just buy SAP APM? | Fair question — APM is the integrated path. This layer is cheaper to iterate, model-transparent, and works across heterogeneous acquired sites before they're all on one platform. |
| Why XGBoost not deep learning? | Tabular at this scale — gradient boosting wins, trains in seconds, explains itself via SHAP. |
| Why Streamlit? | Demo speed. Production is FastAPI + React, model served separately. |

---

## 11. Risk plan

**Cut order:** similarity → data quality panel → cloud deploy → fleet collapses to one plant.

**Never cut:** the copilot, the SAP notification draft, the agent progress panel.

**If Day 4 is at risk, sacrifice Day 3 polish.** A rough dashboard with working agents
beats a beautiful dashboard with none — a dashboard alone is the "simple BI" outcome
their own project notes list as a non-goal.

---

## 12. Needed from Keerthana

| When | What |
|---|---|
| Before Day 2 | `ai4i2020.csv` from UCI into `data/` |
| Before Day 4 | LLM API key (~$1–2), gitignored `.env` |
| Day 3 onward | Run it and react |
| Day 5 | GitHub account (optional, for deployment) |

---

## 13. What sinks it

- Quoting accuracy on an imbalanced dataset
- Copilot stating a number the chart contradicts
- Presenting synthetic timestamps, fault codes or SAP codes as real
- Running out of time before the agents work
- Claiming it predicts "everything" — it predicts a bounded set of failure modes

---

## Sources

- [Novolex Evolves Legacy ERPs on SAP S/4HANA — TCS](https://www.tcs.com/what-we-do/services/consulting/case-study/novolex-sap-s4hana-digital-transformation-business-process)
- [Novolex Operations](https://novolex.com/about/operations/)
- [SAP Asset Performance Management](https://www.sap.com/products/scm/apm.html)
- [AI-Powered Predictive Maintenance with SAP — SAP Community](https://community.sap.com/t5/technology-q-a/ai-powered-predictive-maintenance-with-sap-a-step-by-step-guide/qaq-p/14010593)
- [AI4I 2020 Predictive Maintenance Dataset — UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- [Why Your Predictive Maintenance Pilot is Failing](https://www.oxmaint.com/blog/post/predictive-maintenance-pilot-failure-scaling-industrial-ai)
- [Predictive Maintenance Alerts: How to Reduce Alert Fatigue](https://oxmaint.com/article/predictive-maintenance-alert-fatigue)
- [What Is a Unified Namespace (UNS)?](https://www.iiot-world.com/smart-manufacturing/what-is-a-unified-namespace-and-how-does-it-work-in-manufacturing/)
