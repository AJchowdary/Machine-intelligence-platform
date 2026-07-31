# 5 · The Demo Script

*Seven minutes. Rehearse it twice, timed.*

---

## Before you start

- [ ] `./run.sh` already running, browser open at `localhost:8501`
- [ ] Analysis already run once (so nothing is training while they watch)
- [ ] `machine_profiles/extrusion_line.yaml` open in a second tab
- [ ] Laptop plugged in, notifications off
- [ ] Know your top line's ID and risk figure by heart

**If you changed any file since last launch: restart, don't hot-reload.**
Streamlit only reloads `app.py`, not imported modules.

---

## 0:00 — Frame it (45 sec)

> "Novolex runs blown film extrusion lines. Continuous process — when one stops,
> nothing comes out until it's fixed. Unplanned downtime runs a few thousand
> dollars an hour.
>
> I built a layer that watches the sensors, predicts which line is heading for a
> stop, says which component and what to do, and drafts the maintenance
> notification.
>
> One thing up front: this is the public AI4I 2020 dataset from UCI. The sensor
> values and failure labels are real. The extrusion framing, the plant hierarchy
> and the fault codes are my translation — built so the workflow matches how it
> would actually be used."

**Say the disclosure early, in your own voice.** It buys credibility for
everything after it.

---

## 0:45 — The agents (45 sec)

Click **Analyze**. The five agents appear one at a time.

> "Five agents. Data Quality runs first and can halt everything — scoring
> unvalidated data gives you plausible numbers that are wrong, which is worse
> than nothing. Then diagnostics, prediction, root cause, and a planner that
> turns it into work."

---

## 1:30 — Fleet, and the number that matters (1 min)

Point at **Alerts/week**.

> "Twelve lines, three plants. Look at this one: about 2,850 alerts a week, and
> **2.6% of them are actionable.**
>
> That's not a quirk of my data — the industry benchmark is around 2,000 a week
> at roughly 3%. Operators drown in it, stop reading, and then miss the one that
> mattered. That's the documented number-one reason these programmes get
> abandoned. So most of what I built is about filtering, not detecting."

Then the risk chart:

> "Twelve lines ranked. The dashed line is the alert threshold — notice it's at
> 5%, not 50%. I'll come back to why."

Then plant comparison:

> "Plant 03 runs more than double Plant 02's failure rate. With 100+ facilities,
> that comparison is where I'd start."

---

## 2:30 — Drill into the worst line (1 min)

Line detail → `NVLX-PLT03-EXT-L04`.

> "16.7% risk. Predicted mode: cooling loss. Implicated component: the air ring
> and chiller circuit."

Point at the SHAP bars:

> "This is why. Melt-to-air differential at 7.6 K is the dominant driver."

Then the physical check — **this is the moment**:

> "And here's the part I'd want you to notice. The system checked the model's
> prediction against the documented physics — differential 8.4 K against a fault
> threshold of 8.6, screw speed still high — and it reports that it does **not
> yet** match the full signature.
>
> That's what early warning looks like. It's heading there, not there yet. The
> system tells you that instead of hiding it."

---

## 3:30 — The notification (45 sec)

Alerts & actions → expand the first card.

> "This isn't a dashboard alert. It's a draft SAP PM notification — functional
> location, equipment, priority 2, damage code BLOCKAGE, cause CONTAMINATION,
> required by Thursday morning.
>
> You run S/4HANA, so this lands in the system you already operate rather than in
> another dashboard nobody opens.
>
> And the economics: $3,500 expected cost if ignored, $1,850 to act. Net benefit
> $1,650."

---

## 4:15 — The alert budget (1 min) — **hand over the mouse**

> "This is the control I'd argue is most important, and I've never seen it in a
> demo.
>
> Drag the threshold. At 0.04 you get 177 alerts a week at 53% precision and miss
> one failure. At 0.30, 104 alerts at 87% precision but you miss six.
>
> There's no setting that's good at both. Someone has to decide how many wasted
> callouts you'll absorb per failure caught — and that's an operations decision,
> not a data science one.
>
> Where would you want to sit?"

**Then stop talking and let them move it.** This is the moment the demo becomes a
conversation.

---

## 5:15 — Fault analytics (45 sec)

> "Fault codes ranked by downtime minutes, not event count. Four codes cause 84%
> of downtime. Meanwhile this one fires 3,000 times and costs you 2% — rank by
> count and you'd spend your year on the noisiest alarm instead of the most
> expensive one."

Then the precursor chart:

> "And this is built from fault codes you already collect — no new sensors.
> Drive current irregularity precedes a stop 70% of the time, median three hours
> ahead.
>
> The ten grey bars matter as much. Those codes *look* predictive — some at 56%
> — until you compare them to the base rate. 25% of random moments are followed
> by a stop anyway. So 56% is noise. The analysis tests against that and rejects
> them."

---

## 6:00 — Copilot (45 sec)

Click *"Which line needs attention first?"* — answer appears.

> "Note the caption: it lists the tools it called. The model can't query the
> database or run code. It picks from twelve fixed functions and describes what
> comes back. It never does arithmetic — that's how you guarantee the chat can't
> contradict the chart."

Then click *"What was our revenue last quarter?"*

> "And it declines. It knows what it doesn't know."

---

## 6:45 — Land it (45 sec)

> "Two things I'd want to be straight about.
>
> First, this predicts point-in-time risk. Genuine 'fails in six hours'
> forecasting needs run-to-failure histories per machine — **and your SAP PM
> order history is exactly that.** That's the first thing I'd ask for.
>
> Second, all the machine knowledge is in one config file —" *(open the YAML)*
> "— sensors, failure modes, SAP codes, costs. A different asset class is a new
> profile, not a rewrite. That's the only honest answer I have to 100+ facilities
> that came from acquisitions.
>
> The hard part here was never the model. It's label quality and closing the loop
> back into SAP."

---

## Timing

| Beat | Cumulative |
|---|---|
| Frame + disclosure | 0:45 |
| Agents | 1:30 |
| Fleet | 2:30 |
| Line detail | 3:30 |
| Notification | 4:15 |
| **Alert budget** | 5:15 |
| Fault analytics | 6:00 |
| Copilot | 6:45 |
| Close | 7:30 |

**If you're running long, cut fault analytics.** Never cut the alert budget or
the copilot refusal.

---

## Optional: the learning loop (+1 min)

Only if they ask "does it improve?" or you have time.

> "Press this. It replays the data as six weeks — drift detection,
> feedback-weighted retraining, champion-challenger promotion. Recall goes 0.90
> to 1.00.
>
> Seven models trained, **three rejected** for not beating the incumbent. That
> gate matters; without it you ship a worse model every time the data wobbles.
>
> To be clear: replayed time, not live data.
>
> And there's a trap. Feedback only exists for alerts you raised. Nobody inspects
> a machine the model called healthy, so the failures it missed generate no
> feedback. Train naively on that and your metrics improve while the blind spots
> stay invisible."

---

## Things to do deliberately

| Moment | Why |
|---|---|
| Say the data disclosure first | Buys credibility for everything after |
| Show the "NOT yet matching" physical check | Proves the system self-checks |
| Hand over the mouse at the alert budget | Turns a demo into a conversation |
| Demo the copilot refusal | Limits are more convincing than capability |
| Show the rejected precursors | The rejection is the impressive half |
| Open the YAML at the end | Makes the scalability claim concrete |

## Things never to say

- "97% accurate" — you don't report accuracy, and you should explain why
- "It predicts failures 6 hours ahead" — it doesn't; the lead time is fault-code based
- "It learns from live data" — replayed time
- "SHAP shows the root cause" — attribution, not causation
- "This is production-ready" — it's a demo, and saying so is a strength

---

**Next:** `06_QA_DRILL.md` — the questions you'll get, and how to answer them.
