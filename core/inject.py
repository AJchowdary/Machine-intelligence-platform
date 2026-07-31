"""Live fault injection.

Lets someone degrade a sensor on a chosen machine and watch the whole pipeline
respond -- risk scores, anomaly rates, alerts, costed recommendations.

WHY THIS EXISTS
---------------
A dashboard showing a fixed dataset invites one obvious question: *is any of
this actually computed, or is it a screenshot with charts?* Swapping in a
different file answers it weakly, because a different file could equally be a
different set of hardcoded numbers.

Changing one sensor, on one machine, in front of the person asking, and
watching the risk move -- that answers it properly.

WHAT IS AND IS NOT CHANGED
--------------------------
Injection modifies **sensor readings only**. It never touches the failure
label and never retrains the model. The scores that come back are a model
trained on the original data, scoring inputs it has not seen.

That distinction is the whole point, and it is worth saying out loud:

    "I have not told it this machine is failing. I raised the temperature.
     It worked out the rest."

If injection also moved the labels, the demonstration would be circular -- the
system would be reporting what it had just been told, which proves nothing.

HONESTY
-------
Every injection is a simulation and must be labelled as one wherever its
results are shown. `InjectionResult.disclosure` carries that text so it cannot
be displayed without it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Failure signatures, in the language of the plant rather than of statistics.
MODES: dict[str, str] = {
    "drift": "Gradual drift — a reading creeping away from normal, the "
             "signature of wear, fouling or a slowly failing component.",
    "step": "Step change — a sudden shift, as after a bad setpoint change, a "
            "component swap, or a control loop losing tune.",
    "stuck": "Stuck sensor — the transmitter freezes at one value. The classic "
             "instrument failure, and dangerous because the reading still "
             "looks plausible.",
    "noise": "Erratic readings — wildly unstable output, typical of a loose "
             "connection or a failing transducer.",
}

# Shift sizes in standard deviations.
#
# Capped at 2.5σ deliberately. Larger shifts push readings outside the range
# the model ever saw, and gradient-boosted trees cannot extrapolate: beyond the
# training envelope every input falls into the same boundary leaf, so the
# response stops tracking the input and can even reverse. An injection that
# made a machine look HEALTHIER the harder it was pushed would read as a broken
# demo -- when in fact it is a real and well-understood property of the model
# class. It is flagged rather than hidden: see `extrapolating` below.
SEVERITY: dict[str, float] = {"mild": 0.8, "moderate": 1.6, "severe": 2.5}


@dataclass
class InjectionResult:
    """Modified telemetry plus an honest description of what was done."""

    telemetry: pd.DataFrame
    unit: str
    sensor: str
    mode: str
    severity: str
    rows_affected: int
    before_mean: float
    after_mean: float
    shift_sigma: float
    outside_training_range: float = 0.0
    notes: list[str] = field(default_factory=list)

    @property
    def extrapolating(self) -> bool:
        """Are injected readings beyond anything the model was trained on?

        Above roughly a tenth of the affected rows, the model is guessing: tree
        ensembles do not extrapolate, they saturate. Worth saying so on screen
        rather than presenting a confident number.
        """
        return self.outside_training_range > 0.10

    @property
    def disclosure(self) -> str:
        return (
            f"SIMULATED. {self.rows_affected:,} readings of '{self.sensor}' on "
            f"{self.unit} were altered ({self.mode}, {self.severity}): mean moved "
            f"{self.before_mean:,.3g} -> {self.after_mean:,.3g} "
            f"({self.shift_sigma:+.1f}σ). No failure label was changed and the "
            f"model was not retrained."
        )

    @property
    def headline(self) -> str:
        return f"{self.sensor} on {self.unit.split('-')[-1]} — {self.mode}, {self.severity}"


def injectable_sensors(telemetry: pd.DataFrame, profile) -> list[str]:
    """Numeric channels worth degrading.

    Excludes identifiers, timestamps, the label and any derived feature --
    injecting into a column computed from other columns would be overwritten
    the moment features are rebuilt, producing a confusing no-op.
    """
    skip = {"failure", "func_loc", "ts", "unit_id", "plant", "area", "line"}
    skip |= {m.id.lower() for m in getattr(profile, "failure_modes", [])}

    # Derived features are recomputed from the raw sensors immediately after
    # injection, so writing into one is overwritten before the model ever sees
    # it -- a guaranteed no-op. Offering them in the UI means someone picks
    # "specific energy", nothing happens, and the honest conclusion they draw
    # is that the analytics are fake. Degrade the inputs; the derivations
    # follow on their own, which is the point.
    skip |= {f["name"] for f in getattr(profile, "derived_features", [])}

    out = []
    for col in telemetry.columns:
        if col in skip or col.startswith("_"):
            continue
        # Row keys are numeric and vary, so a naive numeric test happily
        # offers obs_id as something to degrade. Injecting into it changes
        # nothing a model looks at -- the demonstration silently does nothing,
        # which is the worst possible outcome for a feature whose entire job
        # is to prove the analytics are live.
        low = col.lower()
        if low.endswith("_id") or low in {"id", "index", "obs_id", "row", "udi"}:
            continue
        if not pd.api.types.is_numeric_dtype(telemetry[col]):
            continue
        series = telemetry[col].dropna()
        # A constant column cannot be meaningfully degraded, and a binary one
        # is a flag rather than a measurement.
        if series.nunique() <= 2:
            continue
        out.append(col)
    return out


def inject(
    telemetry: pd.DataFrame,
    unit: str,
    sensor: str,
    mode: str = "drift",
    severity: str = "moderate",
    fraction: float = 0.30,
    seed: int = 17,
    profile_for_features=None,
) -> InjectionResult:
    """Degrade one sensor on one machine over the most recent `fraction` of its data.

    Only the tail is affected, because that is what a developing fault looks
    like: the machine ran normally, then began to change. Altering the whole
    history would instead describe a machine that was always broken, which the
    model would read as a different machine rather than a failing one.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}. Options: {list(MODES)}")
    if severity not in SEVERITY:
        raise ValueError(f"Unknown severity {severity!r}. Options: {list(SEVERITY)}")
    if sensor not in telemetry.columns:
        raise ValueError(f"No column {sensor!r} in this dataset.")

    df = telemetry.copy()
    mask = df["func_loc"] == unit
    if not mask.any():
        raise ValueError(f"No machine {unit!r} in this dataset.")

    idx = df.index[mask]
    if "ts" in df.columns:
        idx = df.loc[idx].sort_values("ts").index

    n_tail = max(int(len(idx) * fraction), 1)
    target = idx[-n_tail:]

    original = pd.to_numeric(df.loc[target, sensor], errors="coerce")
    baseline = pd.to_numeric(df.loc[idx, sensor], errors="coerce")
    sigma = float(baseline.std()) or 1.0
    strength = SEVERITY[severity]
    rng = np.random.default_rng(seed)
    notes: list[str] = []

    if mode == "drift":
        # Ramp from no change to the full shift, so early readings stay normal.
        ramp = np.linspace(0.0, 1.0, len(target))
        new = original.to_numpy() + ramp * strength * sigma
        notes.append(f"Ramped over the final {fraction:.0%} of this machine's readings.")

    elif mode == "step":
        new = original.to_numpy() + strength * sigma
        notes.append("Applied as an abrupt shift at the changeover point.")

    elif mode == "stuck":
        frozen = float(original.iloc[0]) if len(original) else float(baseline.mean())
        new = np.full(len(target), frozen)
        notes.append(
            f"Frozen at {frozen:,.4g}. The value stays in range, so a limit "
            "alarm would not fire — only variance-based checks catch this."
        )

    else:  # noise
        new = original.to_numpy() + rng.normal(0, strength * sigma, len(target))
        notes.append("Added random scatter; the mean barely moves, the spread does.")

    # Widen the column to float before writing. Many sensor columns arrive as
    # int64 (rpm, strokes, runtime minutes), and pandas refuses to silently
    # truncate floats into them -- currently a FutureWarning, an error in a
    # later version. Rounding instead would quietly discard small drifts, which
    # is exactly the signal this feature exists to demonstrate.
    if not pd.api.types.is_float_dtype(df[sensor]):
        df[sensor] = df[sensor].astype("float64")
    df.loc[target, sensor] = new

    # Recompute anything derived from this sensor.
    #
    # Without this, raising torque leaves specific_energy_w (torque x rpm) and
    # strain_min_nm (wear x torque) holding their old values. The model then
    # receives a physically impossible machine -- higher torque drawing the
    # same power -- and responds incoherently: risk sometimes FELL when the
    # load was raised. A demo where degrading a machine makes it look healthier
    # is worse than no demo at all.
    #
    # Recomputing keeps the injected reality self-consistent, which is what
    # makes the model's reaction meaningful.
    derived = [f["name"] for f in getattr(profile_for_features, "derived_features", [])] \
        if profile_for_features is not None else []
    if derived:
        from core.db import _derive_features

        df = _derive_features(df, profile_for_features)
        notes.append(
            f"Recomputed {len(derived)} derived feature(s) so the physics stays "
            "consistent: " + ", ".join(derived[:4]) + ("..." if len(derived) > 4 else "")
        )

    # How much of the injected data falls outside the observed envelope?
    lo, hi = float(baseline.min()), float(baseline.max())
    beyond = float(np.mean((new < lo) | (new > hi))) if len(new) else 0.0
    if beyond > 0.10:
        notes.append(
            f"{beyond:.0%} of injected readings fall outside the range the model "
            "was trained on. Beyond that range a tree model saturates rather "
            "than extrapolating, so treat the exact score with caution — the "
            "direction is meaningful, the magnitude less so."
        )

    before = float(original.mean()) if len(original) else float("nan")
    after = float(pd.Series(new).mean())
    shift = (after - before) / sigma if sigma else 0.0

    return InjectionResult(
        telemetry=df, unit=unit, sensor=sensor, mode=mode, severity=severity,
        rows_affected=len(target), before_mean=before, after_mean=after,
        shift_sigma=shift, notes=notes,
    )


def compare(before, after) -> pd.DataFrame:
    """Side-by-side of two AnalysisResults, for showing what moved."""

    def snapshot(res) -> dict:
        pred = res.prediction
        by_line = pred.by_line if pred is not None else pd.DataFrame()
        anomaly = (
            float(by_line["anomaly_share"].mean())
            if "anomaly_share" in by_line.columns and not by_line.empty else float("nan")
        )
        alerting = (
            int(by_line["alerting"].sum())
            if "alerting" in by_line.columns and not by_line.empty else 0
        )
        return {
            "Machines alerting": alerting,
            "Notifications raised": len(res.planner.notifications) if res.planner else 0,
            "Mean anomaly share": anomaly,
            "Exposure at risk ($)": (res.planner.total_exposure
                                     if res.planner is not None else float("nan")),
        }

    b, a = snapshot(before), snapshot(after)
    rows = []
    for key in b:
        bv, av = b[key], a[key]
        if isinstance(bv, float) and np.isnan(bv):
            delta = "—"
        elif isinstance(bv, float):
            delta = f"{av - bv:+.1%}" if abs(bv) <= 1 else f"{av - bv:+,.0f}"
        else:
            delta = f"{av - bv:+d}"
        fmt = (lambda v: f"{v:.1%}") if (isinstance(bv, float) and abs(bv) <= 1) else (
            lambda v: f"{v:,.0f}" if isinstance(v, (int, float)) else str(v))
        rows.append({"Metric": key, "Before": fmt(bv), "After": fmt(av), "Change": delta})
    return pd.DataFrame(rows)
