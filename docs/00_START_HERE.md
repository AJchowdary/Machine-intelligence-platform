# Learning Pack — Start Here

Six documents. Read them in order and you'll be able to defend every number on
screen without notes.

---

## The documents

| # | Document | What it's for | Read when |
|---|---|---|---|
| **01** | [The Domain](01_THE_DOMAIN.md) | What the machine is, what breaks, why it costs money | First. Nothing else makes sense without it |
| **02** | [The Screens](02_THE_SCREENS.md) | Every tab, every number, what to say about it | With the app open next to you |
| **03** | [The Machine Learning](03_THE_ML.md) | Every ML concept, plainly, and why each choice was made | The longest and most important |
| **04** | [The Architecture](04_THE_ARCHITECTURE.md) | How the code fits together | Before any "how did you build it" conversation |
| **05** | [The Demo Script](05_DEMO_SCRIPT.md) | The seven-minute run, beat by beat | Rehearse from this, twice, timed |
| **06** | [Q&A Drill](06_QA_DRILL.md) | Questions you'll get, and answers | Cover the answers, say yours, check |

Plus, in the project root:

- **[README.md](../README.md)** — how to run it, design decisions
- **[LIMITATIONS.md](../LIMITATIONS.md)** — everything a sharp person could catch, said first
- **[BUILD_PLAN.md](../BUILD_PLAN.md)** — how the build was planned

---

## A suggested schedule

**Day 1 — understand it**
Read 01 and 02 with the app open. Click every tab. Move the alert budget slider
and watch the numbers change. Ask the copilot all six suggested questions.

**Day 2 — understand why**
Read 03 slowly. It's the one that turns "I built a dashboard" into "I understand
predictive maintenance." Then 04.

**Day 3 — rehearse**
Read 05. Run the demo out loud, timed, twice. Then work through 06 with the
answers covered.

---

## If you only remember five things

**1 · Accuracy is a trap here.**
Failures are 4.7% of the data. Predicting "nothing fails" scores 95.3% accuracy
and catches nothing. That's why you report recall and PR-AUC instead.

**2 · The threshold is arithmetic, not convention.**
Missing a failure costs ~60× a wasted inspection, so the cutoff sits at 0.05, not
0.5. That saves ~$224,000 in expected cost on this data.

**3 · Alert fatigue is the real enemy.**
2,850 alerts a week, 2.6% actionable. That ratio — not model accuracy — is why
these systems get abandoned. The alert budget slider exists to make the tradeoff
someone's explicit decision.

**4 · Always ask "compared to what?"**
Ten fault codes looked 56% predictive until compared against a 25% base rate.
Then they were noise. A number without a baseline means nothing.

**5 · You only get feedback where you looked.**
Nobody inspects a machine the model called healthy, so its misses generate no
feedback. Train naively on that and the metrics improve while the system quietly
degrades. Naming this unprompted is the strongest thing you can say.

---

## The honest framing of the whole thing

You didn't build a production platform in a few days, and you shouldn't claim to.

What you built is a **working demonstration of how you'd think about the
problem** — where the hard parts are, what the failure modes are, and what you'd
need from them to make it real.

That's what an AI team is actually hiring for.
