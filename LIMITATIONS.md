# Limitations

Everything here is something a knowledgeable person could find. Saying it first
is worth more than being caught by it.

---

## 1. What is real and what is a translation

| | |
|---|---|
| **Real** | Sensor values and failure labels — the public AI4I 2020 dataset (UCI, CC BY 4.0) |
| **Translated** | Extrusion framing, plant hierarchy, fault codes, SAP damage/cause codes |
| **Generated** | Timestamps, machine assignment, nuisance alarms, precursor relationships |

The one-sentence disclosure, said at the start of any demo:

> *"This is the public AI4I 2020 dataset from UCI. The sensor values and failure
> labels are real. The extrusion framing, plant hierarchy and fault codes are my
> translation, built so the workflow matches how this would actually be used."*

If `data/ai4i2020.csv` is absent, a spec-based reconstruction is generated
instead. It matches the real file's joint sensor distribution closely
(torque/rpm correlation −0.87) but runs a higher failure rate (~4.7% vs 3.4%).
The app states which source is in use.

### The four universal test files are synthetic

`bottling_line_labelled.csv`, `compressor_labelled_EU.csv`,
`cnc_plc_tags_labelled.csv` and `press_multiclass_label.csv` are **not real
machine data.** They were generated with a random number generator and a
failure rule written by hand — so the relationship the model discovers in them
is a relationship that was deliberately put there.

Two separate claims, and conflating them is the trap:

| Claim | True? |
|---|---|
| The app hardcodes results for these files | **No.** No component references them; shuffle the label and the model correctly reports no signal, and notifications drop to zero |
| These files are evidence the model works on real machines | **No.** Synthetic data proves the pipeline is general, not that the physics is right |

What they legitimately demonstrate: the system ingests four different asset
types, in different file dialects, with different naming conventions, and
neither knows nor needs to know what any of them are.

**Use AI4I for any headline number.** Use these to show breadth.

> *"Those four are synthetic — I wrote the failure rule, so of course the model
> finds it. What they prove is that nothing is machine-specific: same pipeline,
> four different assets, no code changes. The real numbers come from AI4I."*

---

## 2. Prediction is point-in-time, not a forecast

AI4I rows are independent observations, not run-to-failure histories. The model
answers *"do these operating conditions produce failures?"* — not *"this line
fails in six hours."*

Genuine remaining-useful-life prediction needs run-to-failure sequences per
machine. **Ask for SAP PM order history** — that is exactly what would provide it.

The one honest time-ahead claim in the system is the **fault-code lead time**,
mined from the event log: DRIVE-CURRENT-IRREG precedes a stop 70% of the time,
median 180 minutes ahead. That is real, and it needs no new sensors.

---

## 3. Attribution is not causation

SHAP shows which readings moved the model's score. It does not establish that
high torque *caused* the failure — torque could be a symptom of something
upstream. Confirming causation requires intervention data or maintenance history.

This matters most when a recommendation is "change this setpoint."

---

## 4. Only five failure modes

The taxonomy covers cooling loss, drive overload, screw overstrain, tool wear
and unclassified stops. A real extrusion line has dozens: bearing wear, heater
band failure, gearbox degradation, die lip buildup, resin contamination, air
ring fouling.

Failure modes with no sensor signature — a hairline die crack, a loose fastener
— cannot be predicted by any model. That is physics, not a data shortage.

---

## 5. Availability and OEE are proxies

"Availability" here is uptime lost to fault downtime. True OEE availability
needs planned production time, which telemetry alone doesn't provide.
Performance and quality — the other two OEE factors — need cycle-time targets
and scrap counts that aren't in this data. The UI labels it a proxy.

---

## 6. The cost model is illustrative

Defaults: $500 planned service, $12,000 unplanned failure, $3,000/hr downtime,
15% planned-downtime factor. Reasonable for a film line; not Novolex's numbers.

**All four are editable in the sidebar.** Entering real figures recomputes every
recommendation, the break-even risk and the alert threshold. That's the point —
hand over the keyboard.

---

## 7. The learning loop runs on replayed time

The dataset is static. The loop — drift detection, feedback-weighted
retraining, champion-challenger promotion — is real code, demonstrated by
replaying the existing data as six weekly cycles.

**Never describe it as learning from live data.** Describe it as the loop,
demonstrated on replayed time.

### The selection bias

Feedback exists only for alerts that were **raised**. Nobody inspects a machine
the model called healthy, so the failures it missed generate no feedback at all.

Train naively on that and the model becomes more confident about what it already
gets right while its blind spots stay invisible — and the metrics improve the
whole time. Countered here by keeping ground-truth labels in the training pool
rather than feedback alone.

This is the most important sentence in this document.

---

## 8. Not production software

No authentication, no authorisation, no audit log, no multi-tenancy, no rate
limiting, no CI. SQLite instead of a warehouse. Streamlit instead of a real
frontend. Single-node, single-user, in-memory state.

Production would be FastAPI + React, the model served separately behind a
versioned endpoint, with proper observability.

---

## 9. Scale is a demo scale

10,000 observations, 12 lines, one asset class, one plant hierarchy. Novolex
runs 100+ facilities. Nothing here has been tested at that scale.

The mitigation is architectural rather than tested: machine knowledge lives in
config, so a new asset class is a YAML file. Whether that holds up across a
heterogeneous estate assembled by acquisition is an open question — and the
honest answer to give.

---

## 10. What would make this real

In the order I'd ask for it:

1. **SAP PM notification and order history** — turns failure prediction into
   maintenance planning, and provides the run-to-failure sequences that unlock
   genuine lead-time forecasting
2. **Real PLC tag exports** — to replace the mapping assumptions in the profile
3. **Actual cost figures** — service cost, downtime rate, scrap value per line
4. **Production schedule** — so a recommendation can say *"service it Thursday
   during the changeover"* rather than *"within 72 hours"*
5. **A second asset class** — to prove the config-driven claim rather than
   asserting it
