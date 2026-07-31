# 2 · The Screens

*Every tab, every number, what it means, and what to say about it.*

Numbers below are from one run. Yours may differ slightly — the model retrains
on whatever data is loaded, and different scikit-learn builds pick slightly
different thresholds. **The explanations don't change.**

---

## The sidebar

**Data source.** Upload a CSV and everything recomputes — model retrained,
threshold recalculated, every chart and copilot answer changed. The file must
carry AI4I column names; anything else is rejected with a message naming the
missing columns.

**Cost model.** Three editable figures. These aren't decoration — they drive the
alert threshold, the priority ranking, and every recommendation.

> **Demo move:** hand over the keyboard. *"Put your real downtime cost in."*
> Everything recomputes live.

**Break-even risk.** Computed from your inputs:

```
break-even = planned service ÷ (failure cost + downtime × repair hours)
           = 500 ÷ 30,000 = 1.67%
```

**Above 1.67% risk, acting is cheaper than not acting.** This single number
justifies everything about how the model is tuned.

---

## Agent pipeline

Five rows appearing one at a time as each agent completes.

| Agent | What it does |
|---|---|
| Data Quality | 7 checks. **Can stop everything.** |
| Diagnostics | KPIs, fault Pareto, MTTR, chatter |
| Prediction | Trains models, scores 12 lines, mines precursors |
| Root Cause | SHAP drivers → component → SAP codes |
| Maintenance Planner | Costs it, drafts notifications |

> *"Five agents. Data Quality runs first and can halt the pipeline — scoring
> bad data gives you plausible numbers that are wrong."*

---

## Tab 1 · Fleet

### The KPI strip

| Metric | Example | What it means |
|---|---|---|
| **Lines** | 12 | Machines monitored, across 3 plants |
| **Availability** | 76.5% | Share of time running. Labelled a *proxy* — true OEE availability needs planned production time |
| **Alerts/week** | 2,852 · 2.6% actionable | The machines emit 2,852 warnings weekly. 2.6% mean anything |
| **Lines alerting** | 2 | Above the decision threshold |
| **Model recall** | 0.99 | Catches 99% of real failures |

**The alerts number is your strongest opening.** Industry benchmark is ~2,000
alerts/week at ~3% actionable. Yours matches. Say:

> *"Your operators see about 2,850 warnings a week. Under 3% mean anything. That
> ratio is why these systems get abandoned — people stop reading."*

### Failure risk by line

Horizontal bars, one per machine, coloured red/amber/green. The **dashed vertical
line is the alert threshold** — everything to its right gets acted on.

Notice it sits far left, around 5–9%, not at 50%. That's deliberate and it's the
next section.

### Fleet risk distribution

Donut: how many machines in each tier.

### Plant comparison

Failure rate per plant (bars) against downtime hours (line). Plant 03 runs
roughly 7.4% against 3.1% at Plant 02.

> *"Plant 03 is more than twice the failure rate of Plant 02. With 100+ sites,
> that comparison is where I'd start."*

---

## Tab 2 · Line detail

Pick `NVLX-PLT03-EXT-L04` — the worst one.

### Header

Failure risk 16.7% · Predicted mode: Cooling loss · Component: Air ring /
chiller circuit · Anomalous readings 10%

### Tool life gauge

Screw wear against the 200–240 minute service window. Green/amber/red bands.

### What is driving this score

SHAP bars. Red pushes risk up, green pulls it down. The number on each bar is
the actual sensor reading.

**SHAP explained simply:** it answers *"how much did each reading move the score,
compared to an average machine?"* If melt differential contributes +0.9, that
reading is the main reason this machine looks dangerous.

### Physical check

This one is worth demoing deliberately. Example output:

> *Melt/air differential 8.4 K (fault below 8.6 K), screw 1,721 rpm (fault below
> 1,380) — **NOT yet matching** the cooling-loss signature.*

The system checked the model's prediction against the documented physics and
**reported a partial mismatch.** That's early warning: trending toward the fault,
not yet at it.

> *"The model says cooling loss. The physics says it's close but not there yet.
> The system tells you that rather than hiding it."*

### Sensor history

Four stacked traces over time. Orange diamonds = anomalies. Red X = actual
failures. You can see readings drift before the X's.

### Fault events

Every alarm on this line. Grey dots = nuisance. Red X = real stop. The visual
density of grey is the alert-fatigue problem made visible.

---

## Tab 3 · Alerts & actions

### The alert budget slider

**The most important control in the app.** Drag it and four numbers move:

| Threshold | Alerts/week | Precision | Recall | Missed |
|---|---|---|---|---|
| 0.04 | 177 | 53% | 99% | 1 |
| 0.20 | 113 | 79% | 95% | 6 |
| 0.50 | 94 | 91% | 90% | 12 |
| 0.90 | 86 | 95% | 86% | 16 |

Read it: raise the threshold, get fewer false alarms — but miss more real
failures. **There is no setting that's good at both.**

> *"This is the tradeoff nobody makes explicit. Fewer alerts, more missed
> failures. Where do you want to sit? — you decide, not me."*
>
> Then hand them the mouse.

### Draft SAP PM notifications

For each alerting line, a card with real SAP fields:

```
Type              M2
Functional loc.   NVLX-PLT03-EXT-L04
Equipment         EQ-PLT03-EXT-L04
Priority          2 (High -- within 72h)
Required end      2026-07-09 08:00
Damage code       BLOCKAGE
Cause code        CONTAMINATION
```

Plus economics: cost if ignored ($3,509) vs cost to act ($1,850) vs net benefit
($1,659).

> *"This isn't a dashboard alert. It's a notification a planner could paste
> straight into IW21."*

---

## Tab 4 · Fault analytics

### Fault Pareto

Bars = downtime hours per code. Red = real faults, grey = nuisance. Black line =
cumulative percentage.

Four codes cause ~84% of downtime. Meanwhile `WINDER-TENSION-DEV` fires 3,040
times and causes 2%.

> *"Ranked by downtime minutes, not event count. Rank by count and you'd spend
> your time on the noisiest alarm instead of the most expensive one."*

### Precursor signal strength

Horizontal bars showing **lift** — how much more often a stop follows this code
versus following any random moment. Red dashed line at 1.0 = no better than
chance.

| Code | Lift | Warning |
|---|---|---|
| `DRIVE-CURRENT-IRREG` | **2.8×** | 180 min |
| `CHILLER-PRESS-LOW` | **2.4×** | 133 min |
| `SCREW-VIB-HIGH` | **2.4×** | 236 min |
| 10 other codes | ~1.0× | rejected |

> *"Three real precursors. Drive current irregularity gives you three hours of
> warning. Ten other codes look predictive until you compare them to the base
> rate — 25% of random moments are followed by a stop within 8 hours, so a code
> at 56% precision is telling you nothing."*

**The rejection is the impressive half.** It shows the analysis tests against a
null hypothesis rather than reporting whatever looks good.

### Chattering codes

High frequency, low acknowledgement. These are the ones operators have tuned out.

---

## Tab 5 · Learning loop

Press **Run the learning simulation**. Six cycles run.

| | Start | End |
|---|---|---|
| Recall | 0.900 | 1.000 |
| Precision | 0.316 | 0.559 |

7 models trained, 4 promoted, **3 rejected**.

### The charts

- **Learning history** — recall and precision climbing. Stars mark promotions.
  Flat stretches are cycles where a model was trained and *rejected*.
- **Feedback per cycle** — green confirmed, red false alarms
- **Drift (PSI)** — how far the data moved, against the 0.10 / 0.25 thresholds

### What to say

> *"Real learning loop — drift detection, feedback-weighted retraining,
> champion-challenger promotion. Demonstrated by replaying the data as six weeks.
> **I want to be clear it's replayed time, not live data.**"*

Then the line that lands hardest:

> *"And there's a trap here. Feedback only exists for alerts you raised. Nobody
> inspects a machine the model called healthy — so the failures it missed
> generate no feedback at all. Train naively on that and the model gets more
> confident about what it already knows while the blind spots stay invisible. The
> metrics improve the whole time."*

---

## Tab 6 · Data quality

Seven checks with pass/warn/fail. Provenance. Then model performance:

| Metric | Value | Meaning |
|---|---|---|
| Precision | 0.562 | 56% of alerts were real |
| Recall | 0.992 | 99% of failures caught |
| ROC-AUC | 0.993 | Ranking quality overall |
| PR-AUC | 0.967 | Ranking quality on the rare class — **the one that matters** |

And the caption:

> *Accuracy is deliberately not reported. Failures are 4.7% of observations, so a
> model predicting "no failure" every time would score 95.3% accuracy and catch
> nothing.*

> *"I don't report accuracy. On this data 95.3% accuracy is achievable by
> predicting nothing ever fails."*

---

## Tab 7 · Copilot

Six suggestion buttons plus free text.

**Demo these three, in order:**

1. *"Which line needs attention first?"* — real answer, cites tools used
2. *"How much warning do we get before a stop?"* — the precursor finding
3. *"What was our revenue last quarter?"* — **declines**

The third is the point. A system that knows its limits is more trustworthy than
one that answers everything.

Note the "tools called" caption under each answer. That's the audit trail.

> *"The model can't query the database or run code. It picks from twelve fixed
> functions and describes what comes back. It never does arithmetic — that's how
> you guarantee the chat can't contradict the chart."*

---

**Next:** `03_THE_ML.md` — the machine learning concepts, plainly.
