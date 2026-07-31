"""Generate labelled test files for genuinely different machine types.

    python data/make_universal_files.py

The files in data/test_files/ are all extrusion-shaped -- they were built
before the system became machine-agnostic. They exercise the pipeline, but
they cannot demonstrate the one claim that matters most: that this works on
a machine it has never seen.

These do. Each is a different asset class, with different sensor names, in a
different file dialect, and every one carries a real failure label so the
whole system lights up -- prediction, attribution, fault Pareto, costing.

DESIGN NOTE -- why the physics is real
--------------------------------------
It would be far easier to attach a random label to random sensors. That would
be worse than useless: the model would correctly report no signal, the planner
would correctly refuse to prescribe, and the demo would show a system that
does nothing. Every file below has a genuine, physically-motivated hazard
buried in it, so the model has something true to find.

Which means these files also test the SIGNAL CHECK from the other direction.
`data/test_files/` should still contain a noise file that produces no
predictions -- honest failure and honest success both need proving.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

OUT = PROJECT_ROOT / "data" / "test_files"


def _logistic(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def air_compressor() -> tuple[pd.DataFrame, dict]:
    """Industrial air compressor. European CSV dialect.

    Failure driver: high discharge pressure combined with high oil temperature
    -- the classic overheating signature. Neither alone is dangerous, which is
    what makes it worth a model rather than a threshold.

    Written semicolon-separated with comma decimals, so it also exercises the
    dialect sniffer on a file that would otherwise read as one text column.
    """
    rng = np.random.default_rng(41)
    n = 7000
    units = [f"COMP-{i:02d}" for i in range(1, 7)]

    tp2 = rng.normal(8.6, 1.1, n).clip(0.5, 12)          # discharge pressure, bar
    oil = rng.normal(62, 9, n).clip(20, 110)              # oil temperature, C
    motor = rng.normal(4.2, 0.8, n).clip(0.5, 9)          # motor current, A
    flow = rng.normal(31, 5, n).clip(5, 55)               # air flow, m3/min
    dp = rng.normal(0.35, 0.09, n).clip(0.02, 1.2)        # filter differential

    # The genuine hazard: pressure AND heat together, made worse by a clogged
    # filter. Interaction terms are exactly what a tree model finds and a
    # single-sensor alarm cannot.
    hazard = (
        0.75 * (tp2 - 8.6) / 1.1
        + 0.85 * (oil - 62) / 9
        + 0.60 * ((tp2 - 8.6) / 1.1) * ((oil - 62) / 9)
        + 0.40 * (dp - 0.35) / 0.09
    )
    p = _logistic(hazard - 3.15)
    failure = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "Zeitstempel": pd.date_range("2026-02-01", periods=n, freq="15min").astype(str),
        "Anlage": rng.choice(units, n),
        "Enddruck_bar": tp2.round(2),
        "Oeltemperatur_C": oil.round(1),
        "Motorstrom_A": motor.round(2),
        "Luftstrom_m3min": flow.round(2),
        "Filterdifferenz_bar": dp.round(3),
        "Stoerung": failure,
    })
    return df, {"sep": ";", "decimal": ","}


def bottling_line() -> tuple[pd.DataFrame, dict]:
    """Packaging / bottling line -- the closest analogue to converting plant.

    Failure driver: fill-head vacuum decay interacting with conveyor speed.
    Run the line fast with a weakening vacuum and bottles mis-seat.
    """
    rng = np.random.default_rng(42)
    n = 9000
    units = [f"LINE-{i:02d}" for i in range(1, 13)]

    speed = rng.normal(420, 55, n).clip(180, 620)         # bottles/min
    vac = rng.normal(-0.62, 0.08, n).clip(-0.95, -0.25)   # vacuum, bar
    seal_t = rng.normal(178, 11, n).clip(130, 225)        # seal bar temp, C
    torque = rng.normal(2.1, 0.45, n).clip(0.4, 4.5)      # capper torque, Nm
    hours = rng.uniform(0, 900, n)                        # hours since changeover

    hazard = (
        0.70 * (speed - 420) / 55
        + 0.80 * (vac + 0.62) / 0.08          # vacuum weakening = less negative
        + 0.55 * ((speed - 420) / 55) * ((vac + 0.62) / 0.08)
        + 0.45 * (hours - 450) / 260
        + 0.35 * np.abs(seal_t - 178) / 11
    )
    p = _logistic(hazard - 3.35)
    failure = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-03-01", periods=n, freq="10min").astype(str),
        "line_id": rng.choice(units, n),
        "conveyor_speed_bpm": speed.round(1),
        "fill_head_vacuum_bar": vac.round(3),
        "seal_bar_temp_c": seal_t.round(1),
        "capper_torque_nm": torque.round(2),
        "hours_since_changeover": hours.round(1),
        "reject_event": failure,
    })
    return df, {"sep": ",", "decimal": "."}


def cnc_plc_tags() -> tuple[pd.DataFrame, dict]:
    """CNC machining centre exported straight from the PLC historian.

    Tag names are raw and meaningless to a human reader, which is the point:
    the schema profiler has to work from the numbers, not the names.

    Failure driver: spindle load rising against accumulated tool wear.
    """
    rng = np.random.default_rng(43)
    n = 6500
    units = [f"CNC{i:02d}" for i in range(1, 9)]

    load = rng.normal(58, 13, n).clip(5, 100)             # spindle load %
    vib = rng.gamma(2.4, 0.55, n).clip(0.05, 9)           # vibration mm/s
    coolant = rng.normal(24, 3.5, n).clip(12, 42)         # coolant temp C
    wear = rng.uniform(0, 260, n)                         # tool minutes
    feed = rng.normal(1150, 190, n).clip(300, 2200)       # feed mm/min

    hazard = (
        0.80 * (load - 58) / 13
        + 0.75 * (wear - 130) / 75
        + 0.65 * ((load - 58) / 13) * ((wear - 130) / 75)
        + 0.50 * (vib - 1.3) / 0.9
    )
    p = _logistic(hazard - 3.25)
    failure = (rng.random(n) < p).astype(int)

    df = pd.DataFrame({
        "PLC_TS": pd.date_range("2026-04-01", periods=n, freq="12min").astype(str),
        "ASSET_TAG": rng.choice(units, n),
        "MC.SPDL.LOAD_PV": load.round(2),
        "MC.SPDL.VIB_PV": vib.round(3),
        "MC.CLNT.TEMP_PV": coolant.round(1),
        "MC.TOOL.RUNTIME_MIN": wear.round(0).astype(int),
        "MC.AXIS.FEED_PV": feed.round(0).astype(int),
        "MC.ALM.STOP_FLAG": failure,
    })
    return df, {"sep": ",", "decimal": "."}


def press_multiclass() -> tuple[pd.DataFrame, dict]:
    """Stamping press with a FOUR-CLASS quality grade, not a 0/1 flag.

    This is the awkward case. The label is 1-4, which looks exactly like an
    ordinary integer sensor. If the profiler treats it as one, the answer gets
    fed to the model as a feature and the scores become perfect and worthless.

    The app should detect it as a multi-class label and ask which classes count
    as failures. Grades 3 and 4 are the bad ones.
    """
    rng = np.random.default_rng(44)
    n = 7500
    units = [f"PRESS-{i}" for i in range(1, 7)]

    force = rng.normal(880, 95, n).clip(400, 1400)        # tonnes
    dwell = rng.normal(0.42, 0.08, n).clip(0.1, 0.9)      # seconds
    die_t = rng.normal(148, 16, n).clip(80, 230)          # die temp C
    lube = rng.normal(0.78, 0.15, n).clip(0.1, 1.5)       # lube flow L/min
    strokes = rng.uniform(0, 50000, n)                    # strokes since service

    stress = (
        0.85 * (force - 880) / 95
        + 0.60 * (die_t - 148) / 16
        - 0.70 * (lube - 0.78) / 0.15          # good lube protects
        + 0.55 * (strokes - 25000) / 14000
    )
    # Grade worsens with stress: 1 excellent .. 4 scrap.
    noise = rng.normal(0, 0.75, n)
    score = stress + noise
    grade = np.select(
        [score < -0.35, score < 0.75, score < 1.85],
        [1, 2, 3], default=4,
    )

    df = pd.DataFrame({
        "cycle_time": rng.normal(28.4, 3.1, n).round(2),   # a FLOAT duration --
                                                           # must not be mistaken
                                                           # for the time axis
        "reading_ts": pd.date_range("2026-05-01", periods=n, freq="8min").astype(str),
        "press_unit": rng.choice(units, n),
        "ram_force_tonnes": force.round(1),
        "dwell_seconds": dwell.round(3),
        "die_temp_c": die_t.round(1),
        "lube_flow_lpm": lube.round(3),
        "strokes_since_service": strokes.round(0).astype(int),
        "quality_class": grade,
    })
    return df, {"sep": ",", "decimal": "."}


FILES = [
    ("compressor_labelled_EU.csv", air_compressor,
     "Air compressor · European CSV (semicolon + comma decimals) · labelled"),
    ("bottling_line_labelled.csv", bottling_line,
     "Packaging line · closest analogue to a converting plant · labelled"),
    ("cnc_plc_tags_labelled.csv", cnc_plc_tags,
     "CNC · raw PLC tag names · labelled"),
    ("press_multiclass_label.csv", press_multiclass,
     "Stamping press · 4-class quality grade, not a 0/1 flag"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"Writing to {OUT}\n")
    for name, fn, description in FILES:
        df, dialect = fn()
        path = OUT / name
        df.to_csv(path, index=False, **dialect)
        label_col = df.columns[-1]
        rate = ""
        if set(pd.unique(df[label_col])) <= {0, 1}:
            rate = f" · {df[label_col].mean():.1%} failures"
        else:
            counts = df[label_col].value_counts().sort_index()
            rate = " · classes " + ", ".join(f"{k}:{v}" for k, v in counts.items())
        print(f"  {name}")
        print(f"    {description}")
        print(f"    {len(df):,} rows · {len(df.columns)} cols{rate}")
        print(f"    label column: {label_col!r}\n")


if __name__ == "__main__":
    main()
