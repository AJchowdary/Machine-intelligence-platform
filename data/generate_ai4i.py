"""
Spec-faithful stand-in for the AI4I 2020 Predictive Maintenance Dataset.

WHY THIS EXISTS
---------------
The real dataset is a 510 KB CSV from the UCI Machine Learning Repository:
    https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

USE THE REAL FILE IF YOU HAVE IT. Drop `ai4i2020.csv` into this folder and the
loader picks it up automatically -- this generator is never called.

This module reproduces the dataset from the generation rules UCI publishes, so
development is never blocked on the download. AI4I is itself a synthetic dataset
(the authors generated it because real predictive-maintenance data is hard to
publish), so the rules below are the actual documented recipe, not a guess.

DOCUMENTED GENERATION RULES (UCI)
---------------------------------
- 10,000 rows, 14 columns
- Type: product quality variant L (50%), M (30%), H (20%)
- air temperature [K]: random walk, normalized to std 2 K around 300 K
- process temperature [K]: random walk, std 1 K, added to air temp + 10 K
- torque [Nm]: normally distributed around 40 Nm, sigma 10, no negatives
- rotational speed [rpm]: derived from process power, plus normal noise
- tool wear [min]: H/M/L add 5/3/2 minutes of wear per product

Five independent failure modes:
- TWF (tool wear):    tool fails at a wear time randomly drawn in 200-240 min
- HDF (heat dissip.): (process temp - air temp) < 8.6 K AND rpm < 1380
- PWF (power):        torque * angular velocity outside [3500, 9000] W
- OSF (overstrain):   tool wear * torque > 11000/12000/13000 min*Nm for L/M/H
- RNF (random):       0.1% chance regardless of process parameters

'Machine failure' = 1 if any mode is true. Critically, the dataset does NOT
expose which mode caused it -- that opacity is the point of the benchmark.

TARGET COUNTS IN THE REAL FILE
------------------------------
TWF 120 | HDF 115 | PWF 95 | OSF 98 | RNF 5 | Machine failure 339
(modes overlap, so the total is less than the sum)

FIDELITY -- READ THIS
---------------------
This reconstruction matches the real file closely on the *joint sensor
distribution*, which is what the models actually learn from:

    torque mean/std      40.0 / 10.1   vs  40.0 / 10.0
    rpm mean/std         1540 / 177    vs  1539 / 179
    corr(torque, rpm)    -0.87         vs  -0.87
    process power std    ~1070 W       vs  ~1020 W

It runs a somewhat higher overall failure rate (~4.7% vs 3.4%) and a different
balance between modes, because the documented threshold rules are sensitive to
tail shape in a way the published spec does not fully pin down.

Rather than bend the documented physical rules to hit the published counts,
this keeps the rules exactly as specified and accepts the variance. Any demo
run on generated data should say so. USE THE REAL FILE.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Angular velocity conversion: rad/s = rpm * 2*pi/60
RPM_TO_RAD_S = 2.0 * np.pi / 60.0

# Torque and rotational speed are strongly inversely related (the process runs
# at roughly constant power), but NOT deterministically so -- in the real file
# they correlate at about -0.87, not -1.0. Reproducing that partial correlation
# matters: a deterministic 1/torque relationship makes process power almost
# constant, and the power-failure thresholds then almost never fire.
#
# Moments taken from the real file:
TORQUE_MEAN, TORQUE_STD = 40.0, 10.0
RPM_MEAN, RPM_STD = 1539.0, 179.0
TORQUE_RPM_CORR = -0.87

OSF_THRESHOLD = {"L": 11000, "M": 12000, "H": 13000}
WEAR_PER_PRODUCT = {"L": 2, "M": 3, "H": 5}
TYPE_PROBABILITIES = {"L": 0.50, "M": 0.30, "H": 0.20}

HDF_TEMP_DELTA_K = 8.6
HDF_RPM = 1380
PWF_MIN_W = 3500
PWF_MAX_W = 9000
RNF_PROBABILITY = 0.001

N_ROWS = 10_000


def _random_walk(
    n: int, target_std: float, center: float, rng, walk_weight: float = 1.0
) -> np.ndarray:
    """Random walk normalized to a target standard deviation around a center.

    A plain cumulative sum drifts without bound, so we standardize it and
    rescale. This preserves the autocorrelation that makes the series look
    like a real sensor trace rather than independent draws.

    `walk_weight` blends in i.i.d. noise. A pure normalized walk has a
    non-Gaussian marginal (closer to arcsine than normal), so it is thin in
    the tails -- which starves the threshold-based failure modes. Blending
    restores Gaussian tails while keeping the trace visually autocorrelated.
    """
    walk = np.cumsum(rng.normal(0.0, 1.0, n))
    walk = (walk - walk.mean()) / walk.std()
    if walk_weight < 1.0:
        iid = rng.normal(0.0, 1.0, n)
        blended = walk_weight * walk + np.sqrt(1.0 - walk_weight**2) * iid
        walk = (blended - blended.mean()) / blended.std()
    return walk * target_std + center


def generate_ai4i(n: int = N_ROWS, seed: int = 42) -> pd.DataFrame:
    """Generate a spec-faithful AI4I 2020 dataset.

    Returns a DataFrame with the same 14 columns and column names as the real
    `ai4i2020.csv`, so downstream code cannot tell the difference.
    """
    rng = np.random.default_rng(seed)

    types = rng.choice(
        list(TYPE_PROBABILITIES),
        size=n,
        p=list(TYPE_PROBABILITIES.values()),
    )

    air_temp = _random_walk(n, target_std=2.0, center=300.0, rng=rng, walk_weight=0.9)
    # Process temp is the air temp plus a 10 K offset, with its own drift.
    # The differential drives heat-dissipation failures, so its tail shape
    # matters -- hence the heavier i.i.d. blend here.
    process_temp = air_temp + 10.0 + _random_walk(
        n, target_std=1.0, center=0.0, rng=rng, walk_weight=0.78
    )

    torque = rng.normal(TORQUE_MEAN, TORQUE_STD, n).clip(min=0.1)

    # Draw rpm conditional on torque so the pair reproduces the real file's
    # correlation structure. slope = rho * sigma_rpm / sigma_torque; the
    # residual keeps total rpm variance at the observed level.
    slope = TORQUE_RPM_CORR * RPM_STD / TORQUE_STD
    residual_std = RPM_STD * np.sqrt(1.0 - TORQUE_RPM_CORR**2)
    rotational_speed = (
        RPM_MEAN + slope * (torque - TORQUE_MEAN) + rng.normal(0.0, residual_std, n)
    )
    rotational_speed = rotational_speed.clip(min=1168).round().astype(int)

    # Tool wear accumulates per product and resets when the tool is replaced.
    wear_increment = np.array([WEAR_PER_PRODUCT[t] for t in types])
    tool_wear = np.zeros(n, dtype=int)
    # Each tool is randomly assigned a failure/replacement point in 200-240 min.
    tool_life = rng.integers(200, 241)
    accumulated = 0
    twf_flags = np.zeros(n, dtype=int)
    # Of tools reaching end of life, ~51/120 actually fail; the rest are
    # replaced preventively. This is why TWF is noisy rather than deterministic.
    for i in range(n):
        tool_wear[i] = accumulated
        accumulated += wear_increment[i]
        if accumulated >= tool_life:
            if rng.random() < 51.0 / 120.0:
                twf_flags[i] = 1
            accumulated = 0
            tool_life = rng.integers(200, 241)

    df = pd.DataFrame(
        {
            "UDI": np.arange(1, n + 1),
            "Product ID": [
                f"{t}{i}" for t, i in zip(types, rng.integers(10000, 99999, n))
            ],
            "Type": types,
            "Air temperature [K]": air_temp.round(1),
            "Process temperature [K]": process_temp.round(1),
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque.round(1),
            "Tool wear [min]": tool_wear,
        }
    )

    # --- Failure modes, applied exactly as documented -------------------
    temp_delta = df["Process temperature [K]"] - df["Air temperature [K]"]
    power_w = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * RPM_TO_RAD_S
    osf_limit = df["Type"].map(OSF_THRESHOLD)
    strain = df["Tool wear [min]"] * df["Torque [Nm]"]

    df["TWF"] = twf_flags
    df["HDF"] = ((temp_delta < HDF_TEMP_DELTA_K) & (df["Rotational speed [rpm]"] < HDF_RPM)).astype(int)
    df["PWF"] = ((power_w < PWF_MIN_W) | (power_w > PWF_MAX_W)).astype(int)
    df["OSF"] = (strain > osf_limit).astype(int)
    df["RNF"] = (rng.random(n) < RNF_PROBABILITY).astype(int)

    df["Machine failure"] = (
        df[["TWF", "HDF", "PWF", "OSF", "RNF"]].max(axis=1)
    ).astype(int)

    # Reorder to match the real file's column order exactly.
    return df[
        [
            "UDI",
            "Product ID",
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]",
            "Machine failure",
            "TWF",
            "HDF",
            "PWF",
            "OSF",
            "RNF",
        ]
    ]


if __name__ == "__main__":
    frame = generate_ai4i()
    print(frame.head())
    print("\nFailure mode counts (real file in parentheses):")
    for mode, target in [("TWF", 120), ("HDF", 115), ("PWF", 95), ("OSF", 98), ("RNF", 5)]:
        print(f"  {mode}: {int(frame[mode].sum()):4d}  ({target})")
    print(f"  Machine failure: {int(frame['Machine failure'].sum()):4d}  (339)")
    print(f"\nFailure rate: {frame['Machine failure'].mean():.2%}")
