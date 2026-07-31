# 6 · Q&A Drill

*The questions you'll get. Cover the answers, say yours out loud, then check.*

Grouped by who's asking.

---

## From a data scientist

**"How accurate is it?"**

> "I don't report accuracy, and that's deliberate. Failures are 4.7% of
> observations — a model predicting 'nothing ever fails' scores 95.3% accuracy
> and catches nothing. I report recall 0.99, precision 0.56, PR-AUC 0.97. PR-AUC
> is the honest headline on imbalanced data because ROC-AUC gets flattered by the
> huge negative class."

---

**"Your precision is only 56%. Isn't that bad?"**

> "It's chosen. Missing a failure costs about 60× an unnecessary inspection —
> $30,000 against $500. So the cost-optimal threshold sits around 0.05, not 0.5,
> and accepts more false alarms deliberately. Choosing that over the default
> saves about $224,000 in expected cost on this data.
>
> And it's adjustable —" *(open the alert budget)* "— here's the whole curve. If
> you'd rather sit at 87% precision and miss six more, that's a business
> decision and I can move it."

**This is the single best question you can get.** It converts an apparent
weakness into proof you understand the problem.

---

**"How do you know there's no leakage?"**

> "The dataset has per-mode flag columns — TWF, HDF, PWF, OSF. Those encode the
> answer. They're explicitly excluded from features and `verify.py` asserts it.
>
> I also hit real leakage while building: the learning loop was evaluating on the
> window it had just trained on, producing a fake 1.000 recall and 1.000
> precision. I caught it because those numbers were implausible, and restructured
> it to train on the past and evaluate on the unseen next window."

---

**"Why gradient boosting and not deep learning?"**

> "Tabular data at 10,000 rows is exactly where gradient boosting wins — it beats
> neural networks consistently at this scale, trains in under a second, and gives
> me SHAP for free. Deep learning would need far more data and hand me a black
> box. If we had raw high-frequency vibration waveforms rather than aggregated
> tags, I'd reconsider."

---

**"How far ahead does it predict?"**

> "Two different claims, and I keep them separate.
>
> The classifier is point-in-time: 'these operating conditions produce failures.'
> No time horizon, because AI4I rows are independent observations, not
> run-to-failure sequences.
>
> The genuine time-ahead signal is fault-code lead time: drive current
> irregularity precedes a stop 70% of the time, median 180 minutes. That's mined
> from the event log — no new sensors needed.
>
> For real RUL prediction I'd need run-to-failure histories per machine. Your SAP
> PM order history is exactly that, which is the first thing I'd ask for."

---

**"Isn't SHAP just correlation?"**

> "SHAP gives attribution, not causation — it tells you what moved the model's
> score, not what physically caused the fault. High torque could be the cause or
> a symptom of contaminated resin upstream. Separating them needs intervention
> data.
>
> The system prints that caveat on every explanation. What I do add is a physical
> plausibility check — comparing the prediction against the documented fault
> thresholds — so you can see when the model and the physics disagree."

---

## From a plant or maintenance person

**"How is this different from the alarms we already have?"**

> "Your alarms tell you something already went wrong. This tells you something is
> going to, and which component.
>
> But more usefully — it also analyses the alarms you already have. You get about
> 2,850 a week and 2.6% mean anything. This ranks them by downtime cost rather
> than frequency, flags which ones your operators have stopped acknowledging, and
> finds the three that genuinely give you advance warning."

---

**"We already get too many alerts. Won't this add more?"**

> "That's the right objection and it's why I built this control." *(alert budget)*
>
> "You set the volume explicitly. 177 a week at 53% precision, or 104 at 87% but
> six more missed failures. You choose — I'm not going to pretend there's a
> setting that's good at both.
>
> And the fault analytics work in the opposite direction — they tell you which
> existing alarms to *switch off*."

---

**"How do I know when to trust it?"**

> "Three things on every prediction. A confidence level. The physical check — if
> the model says cooling loss but the temperature differential is comfortable,
> it says so. And the drivers, so you can see the reading it's reacting to.
>
> The copilot also declines questions outside what it knows rather than guessing.
> Systems that answer everything are the ones you learn to distrust."

---

**"What about failures you've never seen?"**

> "Supervised models can't predict failure modes with no training examples —
> that's a hard limit, not a data shortage. Which is why there's an Isolation
> Forest running alongside. It's unsupervised, needs no labels, and flags 'this
> state is unlike anything I've seen' without knowing what it is.
>
> That's also what would work on day one at a plant with no failure history."

---

## From an engineering lead

**"Would this work on our data?"**

> "Above the connection layer, yes. `core/db.py` is the only file that knows it's
> SQLite — swap the connection string for Azure SQL, Snowflake or HANA and
> nothing above it changes.
>
> The real work is tag mapping, and that's config —" *(open the YAML)* "— this
> file is the only asset-specific thing in the system. A converting line or a
> printing press is a new profile, not a rewrite."

---

**"You have 100+ sites with different equipment. How does this scale?"**

> "Honestly? I've proven the architecture, not the scale. One asset class, twelve
> lines.
>
> What I can say is that the design anticipates it: machine knowledge is in
> config, so onboarding is writing a profile rather than forking the codebase.
> Whether that holds across an estate assembled through acquisition is an open
> question, and the way I'd find out is to try a second asset class."

**Admitting the limit is stronger than overclaiming.**

---

**"Why not just buy SAP APM?"**

> "Fair question — APM is the integrated path and it's a real option.
>
> The case for a layer like this: it's cheaper to iterate on, the model is
> transparent rather than vendor-black-box, and it works across heterogeneous
> acquired sites before they're all on one platform. The case against: you're
> maintaining it, and SAP's is supported.
>
> Realistically this is the thing you build to find out whether the value is
> there before committing to the platform spend."

---

**"Is this production-ready?"**

> "No, and I'd be suspicious of anyone who said yes about a few days' work. No
> auth, no audit log, single-node, SQLite, Streamlit.
>
> Production would be FastAPI and React, the model served separately behind a
> versioned endpoint, proper observability. The layering survives that — only the
> edges change.
>
> What I was trying to show is the thinking, not a shippable product."

---

**"How does it stay accurate over time?"**

> "PSI and a KS test compare each new window against the training baseline. Above
> 0.25 PSI, retrain. A challenger trains on accumulated data with technician
> feedback weighted in, and it only ships if it beats the incumbent on data
> neither has seen — three of seven were rejected in my simulation.
>
> And the thing most people miss: feedback only exists for alerts you *raised*.
> Nobody inspects a machine the model called healthy, so the failures it missed
> generate no feedback at all. Train naively on that and the model gets more
> confident about what it already knows while the blind spots stay invisible —
> and the metrics improve the whole time. In production you'd need periodic
> random audits specifically to find what you're missing."

**This is your strongest single answer. Practise it.**

---

## From a manager

**"What's the business case?"**

> "Planned maintenance costs about $3,200. The same failure unplanned costs about
> $30,000 — repair plus lost production. Roughly 10× cheaper to plan than react.
>
> The industry figure for a well-scaled programme is 45–65% reduction in
> unplanned downtime. Not total — anyone promising total is selling something."

---

**"How long to implement for real?"**

> "The model isn't the long pole. Weeks, not months.
>
> The long pole is data: getting historian tags mapped, and getting SAP PM
> history joined to fault codes so there are real labels. That's where these
> projects actually take time, and it's where 80% of them die — the research
> figure is that four in five industrial AI projects never leave pilot, mostly on
> data quality rather than modelling."

---

**"What do you need from us?"**

> "In order:
>
> 1. **SAP PM notification and order history** — turns prediction into planning
>    and unlocks real lead-time forecasting
> 2. **Real PLC tag exports** — replaces the mapping assumptions
> 3. **Actual cost figures** — service cost, downtime rate, scrap value
> 4. **The production schedule** — so it can say 'service it Thursday during the
>    changeover' instead of 'within 72 hours'"

---

## The hard ones

**"This is just a Kaggle dataset with a story on top."**

> "The dataset is public, yes — I said so up front, and the app prints its
> provenance.
>
> What I'd point at is what's around it: the cost-optimal threshold, the alert
> budget, the base-rate test that rejects ten of thirteen precursors, the SAP
> notification output, the tool layer that stops the chat contradicting the
> charts. None of that comes from the dataset. That's the part I'd be doing on
> your data too."

---

**"Did you build this or did AI build it?"**

> "I used AI assistance heavily — I'd expect anyone on an AI team to.
>
> What I'd claim is the decisions. Choosing not to report accuracy. Testing
> precursors against a base rate rather than reporting raw precision. Catching
> that the learning loop was leaking when it hit 1.000. Putting the LLM outside
> the computation so the chat can't contradict a chart. Deciding the output
> should be an SAP notification because you run S/4HANA.
>
> Happy to walk through any file and explain why it's built that way."

**Prepare for this one. It's increasingly common and the honest answer is best.**

---

**"What's the weakest part?"**

> "The failure taxonomy. Five modes, and a real extrusion line has dozens —
> bearings, heater bands, gearbox, die lip buildup. And modes with no sensor
> signature can't be predicted by any model, which is physics rather than a data
> problem.
>
> Second weakest: I've validated the architecture, not the scale."

---

**"Explain SHAP to me."** *(testing depth)*

> "It comes from cooperative game theory. If several players win a prize
> together, how much did each contribute? SHAP treats the sensor readings as
> players and the prediction as the prize, and computes each one's marginal
> contribution across all possible orderings.
>
> Practically: it tells you this specific machine's melt differential pushed its
> score up by 0.9, and process power pulled it down by 0.3. Local, not global —
> it explains *this* prediction, not the model overall."

---

## Have these numbers memorised

| | |
|---|---|
| Lines / plants | 12 / 3 |
| Failure rate | ~4.7% |
| Alerts per week | ~2,850, **2.6% actionable** |
| Recall / precision | 0.99 / 0.56 |
| PR-AUC | 0.97 |
| Threshold | ~0.05, **not 0.5** |
| Break-even risk | 1.67% |
| Cost: plan vs react | $3,200 vs $30,000 |
| Top line | PLT03-EXT-L04 at ~17% |
| Best precursor | DRIVE-CURRENT-IRREG, **2.8× chance, 180 min** |
| Precursors found / tested | **3 of 13** |
| Top 4 fault codes | ~84% of downtime |
| Learning: recall | 0.90 → 1.00 |
| Models trained / rejected | 7 / **3** |

---

## If you get stuck

> "I don't know — let me check."

Then open the app and look it up in front of them.

That is a *better* answer than guessing. You're demonstrating a system built on
not overclaiming; behaving the same way yourself is consistent, not weak.
