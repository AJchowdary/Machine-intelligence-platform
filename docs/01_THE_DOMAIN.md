# 1 · The Domain

*What the machine is, what breaks, and why anyone cares. No code.*

---

## What Novolex makes

Plastic bags, food packaging, sheeting, tubing. Over 100 facilities. The
relevant part of their operation: **three extrusion facilities and six US
converting facilities**, plus two paper mills.

They run **SAP S/4HANA** as their business system — consolidated from a mess of
legacy ERPs after years of acquisitions. That matters more than it sounds; it's
why this demo outputs SAP-shaped work orders.

---

## What a blown film extrusion line does

Six stages, continuous:

1. **Feed** — plastic pellets drop into a hopper
2. **Melt** — a giant screw turns inside a heated barrel, pushing pellets forward.
   Friction and heaters melt them into a thick liquid
3. **Die** — the melt is forced through a ring-shaped opening, forming a tube
4. **Bubble** — air inflates the tube into a tall bubble, thinning the plastic
5. **Cool** — an air ring blows cold air on the bubble so it solidifies
6. **Wind** — rollers collapse the bubble flat and wind it onto a reel

The film gets cut and sealed into bags downstream.

**Key point: it's continuous.** Not like a press stamping one part at a time. The
plastic flows constantly. When something goes wrong, **the line stops** — and
nothing comes out until it's fixed.

---

## The five sensors

These are the five numbers the model sees. Learn what each one means physically.

| Sensor | What it measures | Why it matters |
|---|---|---|
| **Motor torque** | How hard the screw motor is working (Nm) | **The single most-watched signal.** Rising torque means the screw is fighting something — worn flights, wrong melt temperature, contamination |
| **Screw speed** | Screw rotations per minute | Sets throughput. Trades against torque — push more material, the motor works harder |
| **Melt temperature** | Temperature of the molten plastic (K) | Too cold and it won't flow. Too hot and it degrades |
| **Cooling air temp** | Air at the cooling ring (K) | Determines how fast the bubble solidifies |
| **Tool wear** | Minutes since the screw/die was serviced | Everything wears. This is a countdown |

### The two derived numbers that matter most

**Melt/air differential** = melt temp − cooling air temp.

This is *cooling headroom*. Normally around 10 K. When it falls below ~8.6 K, the
bubble isn't cooling fast enough and becomes unstable. It can collapse.

**Process power** = torque × screw speed (converted to watts).

This is the mechanical energy going into the plastic. The design envelope is
roughly 3,500–9,000 W. Below that the process stalls; above it, the motor drive
overloads and trips.

**Cumulative strain** = tool wear × torque.

High torque on a *worn* screw is what actually breaks things. Neither number
alone tells the story — a worn screw running gently is fine, and a new screw
under load is fine. It's the combination.

---

## The four ways it fails

| Fault | What physically happens | The warning sign |
|---|---|---|
| **Cooling loss** (`AIR-RING-LOW-FLOW`) | Air ring blocked or chiller failing. Bubble won't solidify, goes unstable, can collapse | Melt/air differential falling below 8.6 K while running slow |
| **Drive overload** (`DRIVE-OVERLOAD`) | Motor draws too much or too little power. Drive trips to protect itself | Process power leaving the 3,500–9,000 W envelope |
| **Screw overstrain** (`SCREW-TORQUE-HIGH`) | Worn screw under high load. Metal-on-metal, damages the barrel | Cumulative strain exceeding the grade limit (11,000 for low-grade film) |
| **Tool life reached** (`TOOL-LIFE-EXCEEDED`) | Screw/die simply worn out. Expected, not a surprise | Tool wear approaching 200–240 minutes |

Note that the last one is different in kind — it's *scheduled* wear, not a fault.
That's why it gets a lower SAP priority.

---

## The money

Rough figures, and all editable in the app's sidebar:

- Planned service: **$500**
- Unplanned failure: **$12,000** (repair, scrap, labour)
- Downtime: **$3,000/hour**

A typical repair runs 3–8 hours. So an unplanned failure costs roughly:

```
$12,000 + (6 hrs × $3,000) = $30,000
```

Doing the same work as *planned* maintenance costs about **$3,200** — because
planned work slots into a changeover that was happening anyway, so you only lose
a fraction of the production time.

**Roughly 10× cheaper to plan than to react.** That asymmetry is the entire
business case for predictive maintenance, and it's what makes the model's
threshold arithmetic work out the way it does.

---

## Why plants get this wrong

Two findings from the industry research, and both are built into the demo:

**Alert fatigue.** Plants typically receive **2,000+ alerts per week** with only
**~3% requiring action**. A technician sees a code forty times a shift, learns
it means nothing, and stops reading it — then misses the one time it mattered.
Each false dispatch burns 45–90 minutes.

**Pilot purgatory.** Around **80% of industrial AI projects never leave pilot.**
Gartner attributes 85% of AI project failures to data quality. The specific
pattern: a pilot validated on a clean spreadsheet, then meeting a messy
production stream.

Both shaped the design. That's why there's an alert-budget control and why the
Data Quality agent can halt the pipeline.

---

## Words to know

| Term | Meaning |
|---|---|
| **SAP PM** | Plant Maintenance — the SAP module holding equipment records and work orders |
| **Functional location** | SAP's address for a piece of equipment: `NVLX-PLT03-EXT-L04` |
| **Notification** | A SAP PM record saying "something needs attention" — precedes a work order |
| **Damage code / cause code** | SAP's standard vocabulary for what broke and why |
| **ISA-95** | The standard hierarchy: Enterprise → Site → Area → Line |
| **Historian** | The database storing PLC sensor readings over time |
| **PLC** | The industrial computer controlling the machine |
| **OEE** | Overall Equipment Effectiveness = Availability × Performance × Quality |
| **MTBF / MTTR** | Mean Time Between Failures / Mean Time To Repair |
| **Unified Namespace** | The modern architecture pattern: all plant data on one MQTT broker |

---

**Next:** `02_THE_SCREENS.md` — every screen and every number in the app.
