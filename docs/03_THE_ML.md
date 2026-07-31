# 3 · The Machine Learning

*Every concept in the demo, in plain language, with the reason it was chosen.*

No prior ML knowledge assumed. If you understand this document you can defend
every number on screen.

---

## What "the model" actually is

A **gradient-boosted decision tree**. Not a neural network, not deep learning.

**A decision tree** is a flowchart of yes/no questions:

```
Is torque > 62 Nm?
├─ yes → Is tool wear > 200 min?
│        ├─ yes → 78% chance of failure
│        └─ no  → 12% chance
└─ no  → Is melt differential < 8.6 K?
         ├─ yes → 45% chance
         └─ no  → 2% chance
```

One tree is weak. **Boosting** builds hundreds in sequence, where each new tree
focuses on the examples the previous ones got wrong. Their votes are summed into
a final probability.

**Why not deep learning?** On 10,000 rows of tabular data, gradient boosting
beats neural networks — consistently, in benchmark after benchmark. It also
trains in under a second and explains itself. Deep learning needs far more data
and gives you a black box.

> If asked: *"Tabular data at this scale is exactly where gradient boosting wins.
> Neural networks need more data and give you less interpretability."*

---

## The imbalance problem

**Only 4.7% of observations are failures.**

This breaks the obvious metric. Imagine a model that says "no failure" to
everything:

- It is right 95.3% of the time
- It catches **zero** failures
- It is completely worthless

**That's why accuracy is never reported anywhere in this system.**

### The four metrics that are used

| Metric | Question it answers | Value |
|---|---|---|
| **Recall** | Of all real failures, what share did we catch? | 0.992 |
| **Precision** | Of all alerts we raised, what share were real? | 0.562 |
| **ROC-AUC** | How well does it rank risky above safe overall? | 0.993 |
| **PR-AUC** | Same, but focused on the rare class | 0.967 |

**PR-AUC is the one to quote.** ROC-AUC looks flattering on imbalanced data
because it's dominated by the huge negative class. PR-AUC doesn't have that
problem.

Sanity check: the base rate is 4.7%. PR-AUC of 0.967 versus a base rate of 0.047
means the model is *massively* better than random. If PR-AUC were near 0.05,
it would be worthless regardless of what accuracy said.

### How the imbalance is handled

`scale_pos_weight` — failure examples are weighted about 20× during training, so
the model can't get a good score by ignoring them.

---

## The threshold — the most important idea here

The model outputs a probability, 0 to 1. You need a cutoff to decide "alert or
not." **Everyone defaults to 0.5. That is almost always wrong.**

### The arithmetic

```
Cost of missing a failure = $12,000 + (6 hrs × $3,000)  = $30,000
Cost of one unnecessary inspection                       = $500

Ratio: 60 to 1
```

Missing a failure costs sixty times more than a wasted inspection. So you should
be **very** willing to raise alerts.

Break-even:

```
break-even risk = 500 ÷ 30,000 = 1.67%
```

**Above 1.67% risk, acting is cheaper than not acting.**

### What the code does

It tries every possible threshold and computes total expected cost:

```
cost(t) = (missed failures at t × $30,000) + (false alarms at t × $500)
```

Then picks the minimum. It lands around **0.05**, not 0.5.

**Result: choosing 0.047 instead of 0.5 saves about $224,000 in expected cost on
this dataset.**

> If asked "why is your precision only 56%?": *"Deliberately. Missing a failure
> costs 60× a wasted inspection, so the cost-optimal threshold accepts more false
> alarms. Here's the curve — I can move it wherever you want, but that's the
> arithmetic."*

That answer converts an apparent weakness into evidence you understand the
problem.

---

## The three models

### 1 · Failure classifier
Binary: will these conditions produce a failure? Outputs a probability.

### 2 · Failure-mode classifier
Multiclass: *which* failure? Trained **only on failing rows** — the question
"which component" only arises once "will it fail" is yes. Training on everything
would drown the signal in 95% healthy rows.

### 3 · Isolation Forest — anomaly detection

Unsupervised: **needs no labels at all.**

It works by randomly splitting the data. Unusual points get isolated in fewer
splits than normal points — think of finding one person in an empty field versus
in a crowd.

**Why it matters:** most real plants have no failure labels on day one. Nobody
recorded which readings preceded which breakdowns. The classifier can't be
trained; the Isolation Forest can. It's the honest answer to *"what if we don't
have labels?"*

---

## SHAP — explaining a prediction

**SHAP** answers: *how much did each input push this specific prediction up or
down?*

The idea comes from game theory. If five players cooperate to win a prize, how
much did each contribute? SHAP treats the five sensor readings as players and
the prediction as the prize.

Example for line L04:

```
Melt/Air Differential   7.6 K      +0.906   ← raises risk (dominant)
Process Power        6,477 W       −0.310   ← lowers risk
Cooling Air Temp       304.9 K     +0.220   ← raises risk
```

Read: the low melt differential is overwhelmingly why this machine looks
dangerous.

### The caveat you must state

**SHAP shows attribution, not causation.**

It says "this reading moved the score." It does **not** say "this reading caused
the failure." High torque might be the cause — or a symptom of something
upstream, like contaminated resin.

Distinguishing them requires intervention data: change one thing, see what
happens. The system prints this caveat on every explanation.

> *"SHAP shows what moved the model's score. Establishing physical causation
> needs intervention data — I've been careful not to overclaim there."*

Saying this unprompted is a strong signal.

---

## Leakage — the mistake that would kill it

**Leakage** is when information about the answer sneaks into the inputs.

Concretely here: the dataset has columns `TWF`, `HDF`, `PWF`, `OSF` — flags for
*which* failure mode occurred. If those were used as features, the model would
score near-perfect and be **completely useless**, because in production you
don't know the failure mode before the failure.

The code explicitly excludes them, and `verify.py` asserts it.

> If a model scores 0.99+ on everything, suspect leakage before celebrating.

I hit a version of this while building: the learning loop was evaluating on data
it had just trained on, producing a fake 1.000/1.000. Caught and fixed.

---

## Base rate — how the precursor analysis avoids lying

First attempt at the precursor mining produced this:

```
LUBE-CYCLE-DUE      59.4% of the time a stop followed
EDGE-TRIM-JAM       59.3%
HOPPER-LEVEL-LOW    56.2%
```

Looks like every code predicts failures. **It doesn't.**

The missing number: how often does a stop follow *any random moment*? Answer:
**25%**. Stops are frequent enough that a wide window catches one by chance.

So a code at 56% is barely above chance. **Lift** is the fix:

```
lift = code's precision ÷ base rate
```

| Code | Precision | Lift | Verdict |
|---|---|---|---|
| `DRIVE-CURRENT-IRREG` | 70% | **2.8×** | real |
| `CHILLER-PRESS-LOW` | 60% | **2.4×** | real |
| `LUBE-CYCLE-DUE` | 26% | 1.05× | rejected |

**Always ask "compared to what?"** A number with no baseline is meaningless.
This generalises far beyond this project.

---

## Drift — why models decay

A model trained in January is worse in June. Machines age, suppliers change,
seasons shift ambient temperature. Nothing errors; the numbers just quietly stop
being right.

**PSI (Population Stability Index)** measures how far a distribution has moved:

- **< 0.10** — stable
- **0.10–0.25** — moderate, monitor
- **> 0.25** — significant, retrain

A **KS test** runs alongside because PSI uses bins, and binning can hide a shape
change. In my test, a sensor whose *mean barely moved* (−0.5%) but whose
*variance widened* scored PSI 0.90 — a mean-comparison check would have missed it
entirely.

---

## Champion–challenger

When a new model is trained, it does **not** automatically replace the old one.

Both are evaluated on data neither has seen. The challenger ships only if:

- recall improves by more than noise, **or**
- recall holds and precision improves

In the simulation: **7 models trained, 4 promoted, 3 rejected.**

> *"Three of seven challengers were rejected. Without that gate you'd ship a
> worse model every time the data wobbled."*

---

## The selection bias — the most sophisticated point in the project

Feedback arrives only for **alerts that were raised.**

Nobody inspects a machine the model called healthy. So the failures it *missed*
generate no feedback at all.

Train naively on that feedback and:

- the model gets more confident about cases it already handles
- its blind spots stay completely invisible
- **the metrics improve the whole time**

You'd watch a dashboard showing steady improvement while the system quietly got
worse at the thing you most needed.

Countered here by keeping ground-truth labels in the training pool rather than
feedback alone. In production you'd need periodic random audits — inspect some
machines the model called healthy, specifically to find what it's missing.

**Naming this unprompted is the single strongest thing you can say.** Most people
building these systems have never thought about it.

---

## Quick reference

| Term | One line |
|---|---|
| **Gradient boosting** | Hundreds of small decision trees, each fixing the last one's errors |
| **Class imbalance** | Failures are rare, so accuracy is meaningless |
| **Recall** | Share of real failures caught |
| **Precision** | Share of alerts that were real |
| **PR-AUC** | Ranking quality on the rare class — the honest headline metric |
| **Threshold** | The alert cutoff. Set by cost arithmetic, not convention |
| **SHAP** | How much each reading moved this prediction |
| **Isolation Forest** | Finds unusual readings without needing labels |
| **Leakage** | Answer information hiding in the inputs. Produces fake perfection |
| **Base rate** | How often the thing happens anyway. Without it, no number means anything |
| **Lift** | Your rate ÷ base rate. Above 1 is real signal |
| **PSI** | How far the data has drifted from training |
| **Champion–challenger** | New model must beat the old one to ship |
| **Selection bias** | You only get feedback where you looked |

---

**Next:** `04_THE_ARCHITECTURE.md` — how the code is put together.
