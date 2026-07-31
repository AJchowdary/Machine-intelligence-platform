# 8 · Where to Get Data

*What to upload, what each file will actually do, and what to say about it.*

---

## The one thing that decides what you see

Not the machine type. **Whether the file has a failure label.**

The system is machine-agnostic — it profiles columns statistically and infers
roles from the data itself, so a compressor, a CNC and a bottling line all
work. What it cannot invent is a record of things having gone wrong.

| | Unlabelled file | Labelled file |
|---|---|---|
| Schema profiling, column roles | ✅ | ✅ |
| Data quality — 7 checks | ✅ | ✅ |
| Anomaly detection | ✅ | ✅ |
| Per-machine KPIs and ranking | ✅ | ✅ |
| Copilot Q&A | ✅ | ✅ |
| **Failure prediction** | ❌ | ✅ |
| **Root cause / attribution** | ❌ | ✅ |
| **Fault Pareto, MTTR, precursors** | ❌ | ✅ |
| **Cost model, SAP notifications** | ❌ | ✅ |

A label is any column marking a bad outcome: `failure`, `Target`, `breakdown`,
`reject_event`, `MC.ALM.STOP_FLAG`, or a quality grade where some classes are
bad. The profiler usually finds it; if it guesses wrong, override it in the
sidebar before clicking Analyze.

> **If the demo file is unlabelled and someone asks why half the screen is
> quiet:** *"Because nothing here has ever been labelled as a failure. That's
> the honest starting point at most plants — and it's why anomaly detection
> comes first. I'd rather it say that than invent a prediction."*

---

## Start here — no download, no login

`data/test_files/` after running both generators:

```bash
python data/make_test_files.py           # extrusion-shaped
python data/make_universal_files.py      # other machine types, labelled
```

### The universal set — these prove the main claim

Every one is a different asset, different naming convention, and **labelled**,
so the entire pipeline lights up. Measured, not assumed:

| File | Machine | What it proves | Signal |
|---|---|---|---|
| `bottling_line_labelled.csv` | Packaging line | Closest analogue to a converting plant | 5.0x lift, 12 notifications |
| `compressor_labelled_EU.csv` | Air compressor | **European CSV** — semicolon + comma decimals | 4.7x lift, 8 notifications |
| `cnc_plc_tags_labelled.csv` | CNC centre | **Raw PLC tags** — `MC.SPDL.LOAD_PV`, no readable names | 4.4x lift, 8 notifications |
| `press_multiclass_label.csv` | Stamping press | **4-class quality grade**, not a 0/1 flag | 2.7x lift, 6 notifications |

Each hides a real physical hazard — a sensor *interaction*, not a threshold.
The compressor fails on pressure **and** heat together; either alone is
survivable. That's the case a single-sensor alarm cannot catch and a model can.

**`press_multiclass_label.csv` is the sharpest one to demo.** Its label is
`quality_class` holding 1–4, which looks exactly like an ordinary integer
sensor. Treated as one, the answer gets fed to the model as a feature and the
scores come back perfect and worthless. Watch the app detect it as a label and
ask which classes count as failures.

It also carries a `cycle_time` column — a float duration that pandas would
happily convert into a timestamp, quietly costing a real sensor.

### The extrusion set — behaviour under stress

| File | What it exercises |
|---|---|
| `dirty_data.csv` | **Pipeline HALTS** — missing values, dead sensor, impossible readings |
| `renamed_columns.csv` | Auto-mapper resolves six differently-named columns |
| `plc_tags_no_labels.csv` | Unsupervised mode — PLC tags, no labels |
| `struggling_plant.csv` | High failure rate, most lines alerting |
| `healthy_plant.csv` | Low risk — 0 alerting, 0 notifications |
| `drifted_plant.csv` | Different regime — threshold shifts |
| `small_sample.csv` | 400 rows — warns about too few failures |
| `wrong_columns.csv` | Sales data — rejected, not machine data |

**`dirty_data.csv` is the most persuasive file you have.**

> *"Bad data doesn't get scored — it stops. Gartner puts most AI project
> failures on data quality, and the pattern is always a pilot validated on a
> clean extract meeting a messy stream."*

---

## Real public datasets

### AI4I 2020 — download this one before the demo

[archive.ics.uci.edu/dataset/601](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
· no login · CC BY 4.0 · 10,000 rows

Click **Download**, unzip, put `ai4i2020.csv` in `data/`, delete the database,
re-run. Five labelled failure modes (tool wear, heat dissipation, power,
overstrain, random) and ~3.4% failures — genuinely imbalanced, which is the
whole reason accuracy is never reported.

Do this so the provenance line reads **"UCI AI4I 2020"** instead of
**"RECONSTRUCTED."** Someone will ask where the data came from, and a real
citation is worth more than any chart.

### Others worth trying

| Dataset | Machine | Login? | Note |
|---|---|---|---|
| [MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset) | Metro air compressor | No | Large; genuine industrial time series |
| [Hydraulic systems](https://archive.ics.uci.edu/ml/datasets/Condition+monitoring+of+hydraulic+systems) | Hydraulic rig | No | Multi-file, needs assembling |
| [Azure PdM](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance) | Rotating equipment | Kaggle | Telemetry + failures in separate files |
| [NASA C-MAPSS](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps) | Turbofan | Kaggle | Unnamed sensors — good profiler test |
| [Pump sensor data](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data) | Water pump | Kaggle | `sensor_00`…`sensor_51`, text status label |
| [kokikwbt/predictive-maintenance](https://github.com/kokikwbt/predictive-maintenance) | Collection | No | Nine datasets with loaders |

**These now work.** An earlier version of this document said they didn't —
that was true when machine knowledge was hardcoded in an extrusion profile,
and stopped being true when the schema profiler replaced it. If you rehearsed
the old answer, drop it.

What can still fail is honest: a file with no numeric columns, fewer than two
usable sensors, or so little data that the quality agent refuses to proceed.

---

## Making your own

Any table works. The profiler needs no particular names — it classifies each
column from the data itself:

- **≥ 2 numeric columns that vary** — the sensors. Constants are discarded.
- **A machine id** — repeating values, moderate cardinality. Optional; without
  one the app creates synthetic units.
- **A timestamp** — optional, but ordering is what makes drift and lead-time
  analysis possible.
- **A label** — optional, and the difference between the two columns of the
  table at the top of this page.

Separator, decimal mark and encoding are sniffed. Semicolon files with comma
decimals — the standard German and French export — are handled.

---

## What to say when a file underperforms

Three different situations, three different answers. Mixing them up is the
fastest way to lose credibility.

**No label** → *"Unsupervised. Anomaly detection needs no labels; prediction
does. This is where most plants genuinely start."*

**Labelled, but no signal** → *"The model reports no predictive power on this
data, so the planner refuses to prescribe and the Root Cause tab shows nothing.
That refusal is the feature. A system that always produces a confident answer
is a system you cannot trust when it matters."*

**Halted on quality** → *"It stopped before scoring. It won't produce a number
it can't stand behind."*

---

## Sources

- [AI4I 2020 — UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
- [MetroPT-3 — UCI](https://archive.ics.uci.edu/dataset/791/metropt+3+dataset)
- [Condition monitoring of hydraulic systems — UCI](https://archive.ics.uci.edu/ml/datasets/Condition+monitoring+of+hydraulic+systems)
- [Microsoft Azure Predictive Maintenance — Kaggle](https://www.kaggle.com/datasets/arnabbiswas1/microsoft-azure-predictive-maintenance)
- [NASA C-MAPSS — Kaggle](https://www.kaggle.com/datasets/behrad3d/nasa-cmaps)
- [Pump sensor data — Kaggle](https://www.kaggle.com/datasets/nphantawee/pump-sensor-data)
- [Predictive maintenance dataset collection — GitHub](https://github.com/kokikwbt/predictive-maintenance)
