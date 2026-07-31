"""Generate test files for exercising the app.

    python data/make_test_files.py

Writes several CSVs to data/test_files/, each designed to trigger a different
behaviour. Upload them through the sidebar and check the app does what the
table below says it should.

This doubles as a demo asset: uploading the dirty file and watching the Data
Quality agent halt the pipeline is more convincing than describing it.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from data.generate_ai4i import generate_ai4i

OUT = PROJECT_ROOT / "data" / "test_files"


def healthy_plant() -> pd.DataFrame:
    """A well-run plant: fewer failures, gentler operating conditions.

    Expect: low risk everywhere, few or no notifications, a quieter Pareto.
    """
    df = generate_ai4i(n=6000, seed=101)
    # Ease off the load and give the cooling more headroom.
    df["Torque [Nm]"] = (df["Torque [Nm]"] * 0.85).round(1)
    df["Tool wear [min]"] = (df["Tool wear [min]"] * 0.6).astype(int)
    df["Process temperature [K]"] = (df["Process temperature [K]"] + 1.5).round(1)
    # Recompute the physics-driven flags for the new conditions.
    return _recompute_labels(df)


def struggling_plant() -> pd.DataFrame:
    """A plant in trouble: heavy load, worn tooling, marginal cooling.

    Expect: many lines alerting, several notifications, high failure rate.
    """
    # Deliberately restrained. Pushing torque hard sends process power outside
    # the envelope on almost every row, giving a ~47% failure rate -- which is
    # not a struggling plant, it is a broken one, and it would make the model
    # look trivially easy. A realistic bad plant runs ~10-15%.
    df = generate_ai4i(n=6000, seed=202)
    df["Torque [Nm]"] = (df["Torque [Nm]"] * 1.08).round(1)
    df["Tool wear [min]"] = np.clip(df["Tool wear [min]"] * 1.35, 0, 260).astype(int)
    df["Process temperature [K]"] = (df["Process temperature [K]"] - 0.6).round(1)
    return _recompute_labels(df)


def drifted_plant() -> pd.DataFrame:
    """Same plant, different regime -- a resin change, say.

    Expect: the model retrains and the threshold moves noticeably. Useful for
    showing that nothing is baked in.
    """
    df = generate_ai4i(n=8000, seed=303)
    df["Air temperature [K]"] = (df["Air temperature [K]"] + 4.0).round(1)
    df["Process temperature [K]"] = (df["Process temperature [K]"] + 3.0).round(1)
    df["Rotational speed [rpm]"] = (df["Rotational speed [rpm]"] * 1.15).astype(int)
    return _recompute_labels(df)


def dirty_data() -> pd.DataFrame:
    """Deliberately broken: missing values, out-of-range readings, a dead sensor.

    Expect: the Data Quality agent HALTS the pipeline and explains why.
    This is the most useful file to demo.
    """
    df = generate_ai4i(n=4000, seed=404)
    rng = np.random.default_rng(7)

    # 18% of melt temperature readings missing -- above the 10% fail threshold.
    idx = rng.choice(len(df), size=int(len(df) * 0.18), replace=False)
    df.loc[idx, "Process temperature [K]"] = np.nan

    # Torque readings that are physically impossible.
    idx = rng.choice(len(df), size=int(len(df) * 0.08), replace=False)
    df.loc[idx, "Torque [Nm]"] = 999.9

    # A transmitter frozen at one value -- the classic dead-sensor signature.
    df.loc[: len(df) // 2, "Rotational speed [rpm]"] = 1500

    return df


def small_sample() -> pd.DataFrame:
    """Only 400 rows -- barely enough to train on.

    Expect: it runs, but the Data Quality agent WARNS that there are too few
    failures for reliable supervised learning.
    """
    return _recompute_labels(generate_ai4i(n=400, seed=505))


def wrong_columns() -> pd.DataFrame:
    """A perfectly valid CSV that simply isn't machine data.

    Expect: REJECTED at upload, naming the missing columns. Worth demoing.
    """
    rng = np.random.default_rng(9)
    return pd.DataFrame(
        {
            "date": pd.date_range("2026-01-01", periods=500, freq="D").astype(str),
            "region": rng.choice(["North", "South", "East"], 500),
            "units_sold": rng.integers(50, 500, 500),
            "revenue_usd": (rng.random(500) * 10000).round(2),
        }
    )


def renamed_columns() -> pd.DataFrame:
    """Same data, completely different column names -- a different plant's export.

    Expect: the auto-mapper identifies every channel and shows you the mapping.
    """
    df = _recompute_labels(generate_ai4i(n=5000, seed=606))
    return df.rename(
        columns={
            "Air temperature [K]": "AMBIENT_AIR_TEMP",
            "Process temperature [K]": "BARREL_MELT_TEMP_C",
            "Rotational speed [rpm]": "screw_speed_rpm",
            "Torque [Nm]": "MotorTorque",
            "Tool wear [min]": "tool_runtime_minutes",
            "Type": "product_variant",
            "Machine failure": "breakdown_flag",
        }
    )[
        ["AMBIENT_AIR_TEMP", "BARREL_MELT_TEMP_C", "screw_speed_rpm",
         "MotorTorque", "tool_runtime_minutes", "product_variant", "breakdown_flag"]
    ]


def plc_tags_no_labels() -> pd.DataFrame:
    """Raw PLC tag names, and NO failure labels -- the realistic starting point.

    Expect: mapped successfully, then runs in UNSUPERVISED mode. Anomaly
    detection works; failure prediction and costing are unavailable.
    """
    df = generate_ai4i(n=5000, seed=707)
    out = pd.DataFrame({
        "TIMESTAMP": pd.date_range("2026-05-01", periods=len(df), freq="h").astype(str),
        "EXT.L03.AIRRING.TEMP_PV": df["Air temperature [K]"],
        "EXT.L03.BARREL.MELT_TEMP_PV": df["Process temperature [K]"],
        "EXT.L03.SCREW.SPEED_PV": df["Rotational speed [rpm]"],
        "EXT.L03.DRIVE.TORQUE_PV": df["Torque [Nm]"],
        "EXT.L03.SCREW.RUNTIME_SINCE_SVC": df["Tool wear [min]"],
    })
    return out


def _recompute_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Re-apply the documented physical failure rules after altering sensors.

    Without this, the labels would describe the original conditions while the
    sensors describe the new ones -- which would silently teach the model
    nonsense.
    """
    rng = np.random.default_rng(1)
    rpm_to_rad_s = 2.0 * np.pi / 60.0

    temp_delta = df["Process temperature [K]"] - df["Air temperature [K]"]
    power = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * rpm_to_rad_s
    strain = df["Tool wear [min]"] * df["Torque [Nm]"]
    limits = df["Type"].map({"L": 11000, "M": 12000, "H": 13000})

    df["HDF"] = ((temp_delta < 8.6) & (df["Rotational speed [rpm]"] < 1380)).astype(int)
    df["PWF"] = ((power < 3500) | (power > 9000)).astype(int)
    df["OSF"] = (strain > limits).astype(int)
    df["TWF"] = ((df["Tool wear [min]"] >= 200) & (rng.random(len(df)) < 0.4)).astype(int)
    df["RNF"] = (rng.random(len(df)) < 0.001).astype(int)
    df["Machine failure"] = df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1).astype(int)
    return df


FILES = [
    ("healthy_plant.csv", healthy_plant, "Low risk, few or no notifications"),
    ("struggling_plant.csv", struggling_plant, "Many lines alerting, high failure rate"),
    ("drifted_plant.csv", drifted_plant, "Different regime -- threshold shifts"),
    ("dirty_data.csv", dirty_data, "Data Quality HALTS the pipeline"),
    ("small_sample.csv", small_sample, "Runs, but warns about too few failures"),
    ("renamed_columns.csv", renamed_columns, "Auto-mapper identifies every channel"),
    ("plc_tags_no_labels.csv", plc_tags_no_labels, "Maps, then runs UNSUPERVISED"),
    ("wrong_columns.csv", wrong_columns, "Not recognised as machine data"),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 74)
    print("TEST FILES")
    print("=" * 74)
    for name, fn, expected in FILES:
        df = fn()
        path = OUT / name
        df.to_csv(path, index=False)
        rate = (
            f"{df['Machine failure'].mean():.1%}"
            if "Machine failure" in df.columns
            else "n/a"
        )
        print(f"  {name:<24} {len(df):>6,} rows · failures {rate:>6}")
        print(f"  {'':24} -> {expected}")
    print()
    print(f"  Written to: {OUT}")
    print("  Upload each through the sidebar and confirm the expected behaviour.")


if __name__ == "__main__":
    main()
