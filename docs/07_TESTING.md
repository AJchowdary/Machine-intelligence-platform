# 7 · Testing It Yourself

*Prove to yourself that nothing is faked before you have to prove it to someone
else.*

---

## First: what will and won't work

**Any machine CSV works.** The schema profiler classifies each column from the
data itself — no particular names required. Separator, decimal mark and
encoding are sniffed, so semicolon files with comma decimals are fine.

> An earlier version of this page said a random CSV would be rejected and that
> AI4I column names were required. That was true when machine knowledge was
> hardcoded in the extrusion profile. The schema profiler replaced that. **If
> you rehearsed the old answer, drop it** — claiming a limitation you no longer
> have is as damaging as claiming a capability you don't.

What still legitimately fails:

| Situation | What happens |
|---|---|
| Fewer than 2 varying numeric columns | Rejected — nothing to analyse |
| No failure label | Runs unsupervised: anomalies yes, prediction no |
| Labelled but unpredictable | Trains, reports no signal, **refuses to prescribe** |
| Too few rows or too many gaps | Data Quality halts before scoring |

Those four are the interesting cases. Rehearse them — they're where the design
shows.

---

## Generate the test set

```bash
python data/make_test_files.py           # extrusion-shaped, 8 files
python data/make_universal_files.py      # other machines, labelled, 4 files
```

Writes to `data/test_files/`. Upload each through the sidebar.

### The universal files — different machines, all labelled

| File | Machine | Proves | Measured |
|---|---|---|---|
| `bottling_line_labelled.csv` | Packaging line | Nearest analogue to a converting plant | 5.0x lift, 12 notifications |
| `compressor_labelled_EU.csv` | Air compressor | European CSV dialect handled | 4.7x lift, 8 notifications |
| `cnc_plc_tags_labelled.csv` | CNC | Raw PLC tags, no readable names | 4.4x lift, 8 notifications |
| `press_multiclass_label.csv` | Stamping press | 4-class label caught, not fed to the model | 2.7x lift, 6 notifications |

These demonstrate machine-agnosticism. The extrusion set below demonstrates
behaviour under stress.

---

## What each one should do

| File | Rows | Failures | Expected |
|---|---|---|---|
| `healthy_plant.csv` | 6,000 | 3.5% | Everything green. **0 lines alerting, 0 notifications.** |
| `struggling_plant.csv` | 6,000 | 23.4% | **All 12 lines alerting**, 12 notifications, recall 1.000 |
| `drifted_plant.csv` | 8,000 | 10.2% | Runs fine, but the **threshold moves to ~0.012** — proof it retrains |
| `small_sample.csv` | 400 | 6.0% | Runs, Data Quality shows **WARN** — too few failures to be reliable |
| `dirty_data.csv` | 4,000 | 4.7% | **PIPELINE HALTS.** Data Quality FAIL. |
| `wrong_columns.csv` | 500 | n/a | **REJECTED at upload**, naming the missing columns |

I've verified all six produce exactly this.

---

## The two worth demoing

### `dirty_data.csv` — the refusal

Contains 18% missing melt temperature, 8% physically impossible torque readings,
and a screw-speed sensor frozen at 1500 rpm.

Upload it and the app stops. Red banner, no charts, and the Data Quality tab
explains each failure.

> *"Watch what happens with bad data. It doesn't score it — it stops and tells
> you why. Gartner puts 85% of AI project failures on data quality, and the
> pattern is always a pilot validated on a clean extract meeting a messy
> production stream. Scoring that gives you plausible numbers that are wrong,
> which is worse than nothing."*

### `wrong_columns.csv` — the rejection

A perfectly valid sales spreadsheet. Rejected at upload with a message listing
exactly which columns are missing and what the profile expects.

> *"And if you hand it something that isn't machine data, it tells you precisely
> what's missing rather than crashing."*

---

## What to check on each upload

**Do the numbers actually move?** Compare before and after:

- Threshold in the Fleet KPI strip
- Which line is top of the risk chart
- How many notifications got drafted
- Model recall and PR-AUC on the Data Quality tab

If those change, the model genuinely retrained. If they didn't, something is
cached.

**Does the copilot follow?** After uploading, ask *"which line needs attention
first?"* — it should name the new top line, not the old one. That's the tool
layer proving itself.

---

## Testing the alert budget

On any dataset, drag the threshold slider from left to right and watch:

- alerts/week **falls**
- precision **rises**
- recall **falls**
- missed failures **rises**

If precision and recall both went up, something would be wrong. They trade
against each other by construction.

---

## Testing the copilot's limits

Type questions it shouldn't answer:

- "What was our revenue last quarter?"
- "Who should we hire?"
- "What's the weather tomorrow?"
- "What's our stock price?"

All four should decline. Then try one it *should* answer but phrased oddly —
*"which machine is in the worst shape"* — and check it still routes correctly.

---

## The full verification suite

```bash
python verify.py
```

44 checks. Runs the whole pipeline and asserts:

- tool outputs match chart values exactly
- metrics don't overclaim (warns if scores look suspiciously good — a leakage
  smell)
- the copilot declines out-of-scope questions
- every chart renders against real pipeline output
- the learning loop's feedback isn't degenerate
- the causation caveat is present

Run it before the demo. If anything fails, don't demo until it's fixed.

---

## Running the real dataset

Worth doing before the demo so the provenance line reads *"UCI AI4I 2020"*
rather than *"RECONSTRUCTED"*:

1. Download from
   [UCI](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)
2. Unzip `ai4i2020.csv` into `data/`
3. `rm /tmp/plant.db`
4. `./run.sh`

Expect ~339 failures at 3.4% — slightly lower than the reconstruction's 4.7%,
so the threshold and alert counts will shift a little.

---

## If something looks wrong

**Numbers didn't change after upload** — Streamlit cached them. Restart:

```bash
find . -name __pycache__ -type d -exec rm -rf {} + 2>/dev/null
./run.sh
```

**`ImportError` on a name that exists** — the server is running old modules in
memory. Streamlit only hot-reloads `app.py`, not imports. Full restart.

**Everything is 1.000** — suspect leakage before celebrating. That's what the
warning in `verify.py` is for.

**Model recall dropped a lot on a new file** — probably fine. A dataset with
different physics is genuinely harder or easier. Check the Data Quality tab for
warnings first.
