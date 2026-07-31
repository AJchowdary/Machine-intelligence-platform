# 9 · Microsoft Fabric — what it is and how your demo fits

*They mentioned Fabric. This is what to know, and what to say.*

---

## What Fabric is, in one paragraph

Microsoft Fabric is a single SaaS platform that bundles what used to be six or
seven separate Azure services — data ingestion, a data lake, a warehouse, a
real-time streaming database, notebooks for machine learning, and Power BI —
into one product with one storage layer and one bill.

The storage layer is **OneLake**. Everything writes to it and reads from it in
one open format (Delta Parquet), which is the actual selling point: no copying
data between a lake, a warehouse and a BI tool, each with its own format and
its own drift.

For a manufacturer, the piece that matters is **Real-Time Intelligence** — the
part built for sensor data arriving continuously rather than in nightly batches.

---

## How a manufacturer uses it

Microsoft publishes a
[predictive maintenance reference architecture](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/architectures/predictive-maintenance)
that describes exactly this. Four phases:

**1 · Ingest** — PLC and SCADA data streams off the factory floor through
**Eventstream**, typically via OPC-UA over MQTT, at subsecond latency. Slower
context — maintenance history, technician shifts, spare part costs — arrives
daily from CMMS and SAP.

**2 · Store and enrich** — telemetry lands in **Eventhouse**, a KQL database
tuned for time-series. Asset metadata, hierarchies and maintenance history sit
in **OneLake**. Events are enriched with asset context as they arrive, not
later.

**3 · Train and score** — **Fabric Data Science** (notebooks, MLflow) trains
failure-prediction models and scores the live stream.

**4 · Visualise and act** — **Real-Time Dashboards** and **Power BI** for
people; **Activator** for machines, firing notifications to technicians and
triggering downstream workflows when a rule or a prediction crosses a line.

The published outcomes are worth knowing: one architecture handles **over a
million IIoT events per hour from 30,000 tags across 40 factories**.

---

## Where your project fits

| You built | It becomes |
|---|---|
| CSV upload | **Eventstream** — PLC/OPC-UA over MQTT |
| SQLite star schema | **Eventhouse** (hot time-series) + **OneLake** (asset metadata) |
| Data Quality agent | **Update policies** — validate on arrival, quarantine bad rows |
| Diagnostics agent | **KQL queries** + Real-Time Dashboard |
| Prediction + Root Cause | **Fabric Data Science** — largely the same Python, MLflow registry |
| Maintenance Planner | **Activator** — notify technicians, raise the SAP PM notification |
| Copilot | **Fabric Copilot** — natural language over KQL |
| Learning loop | **MLflow model registry** + scheduled retraining |
| Streamlit UI | **Real-Time Dashboard** + Power BI |

Note what *doesn't* change: the cost-optimal threshold, the alert budget, the
signal check, the refusal to prescribe from a model with no predictive power.
Fabric has no opinion on any of that. It moves and stores data extremely well
and leaves every judgement call to you.

**That is the argument.** You didn't build a competitor to Fabric. You built
the decision layer that has to be designed regardless of which platform sits
underneath — and you can hand it over already knowing where each piece lands.

---

## What to say

**If asked "do you know Fabric?"** — don't overclaim. Overclaiming a platform
is checkable in about two questions.

> *"I haven't shipped on Fabric. I read the predictive maintenance reference
> architecture while building this, and the mapping is fairly direct — my
> ingest is Eventstream, my SQLite is Eventhouse plus OneLake, prediction and
> root cause are Fabric Data Science, and the planner is Activator raising the
> notification. What I'd want to learn is the operational side: capacity
> sizing, update policies, how you're handling late and out-of-order events."*

**If asked why you didn't build it on Fabric** —

> *"A demo needs to run on a laptop and be inspectable end to end. What I
> wanted to prove is the analytics judgement, not that I can provision a
> capacity. The pieces that would move to Fabric are the plumbing; the pieces
> that took thought — threshold economics, the signal check, the alert budget
> — port unchanged."*

**The question worth asking them.** Ask what they're doing about the gap
between an anomaly firing and a technician acting. Fabric closes it
technically with Activator. The hard part is deciding *which* anomalies are
worth a notification — which is the alert budget in your Alerts tab, and the
part most pilots skip.

---

## Vocabulary

| Term | What it is |
|---|---|
| **OneLake** | The single storage layer. One copy, open Delta format |
| **Eventstream** | Ingestion for continuous data — MQTT, Kafka, IoT Hub |
| **Eventhouse** | Time-series database. Very fast over sensor data |
| **KQL** | Kusto Query Language — Eventhouse's query language, built for time-series |
| **Activator** | Rules engine. Watches streams, triggers alerts and workflows |
| **Real-Time Dashboard** | Live operational screens over KQL |
| **Lakehouse** | Lake storage with table semantics, for batch and notebooks |
| **Medallion** | Bronze (raw) → Silver (cleaned) → Gold (aggregated) layering |
| **Capacity** | The unit you buy (F2, F64…). Everything draws from a shared pool |
| **Direct Lake** | Power BI reading OneLake directly — no import, no copy |

**KQL is worth an hour of your time.** It's the one genuinely new thing here
and it reads close to SQL:

```kql
Telemetry
| where Timestamp > ago(24h)
| summarize avg(Torque), max(Vibration) by MachineId, bin(Timestamp, 5m)
| where max_Vibration > 8.0
```

Being able to read that in the room is worth more than knowing every service
name.

---

## Honest gaps

Say these before someone finds them:

- **You haven't used Fabric.** Reading a reference architecture is not
  operating a platform.
- **Streaming is genuinely different from batch.** Late data, out-of-order
  events, windowing and watermarks are real problems your CSV pipeline never
  had to solve.
- **Capacity planning is a discipline.** Fabric bills against a shared
  capacity, and a badly written KQL query can starve a dashboard.
- **Your learning loop replays static data.** On Fabric it would be a
  scheduled job against genuinely new data — the logic holds, the trigger
  changes.

---

## Sources

- [Predictive maintenance reference architecture — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/architectures/predictive-maintenance)
- [Connected factory reference architecture — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/architectures/connected-factory)
- [Real-Time Intelligence overview — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/overview)
- [Eventhouse — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/eventhouse)
- [Activator — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/real-time-intelligence/data-activator/activator-introduction)
- [OneLake — Microsoft Learn](https://learn.microsoft.com/en-us/fabric/onelake/onelake-overview)
