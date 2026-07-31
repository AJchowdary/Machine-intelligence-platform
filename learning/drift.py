"""Drift detection.

A model trained on last quarter's data degrades silently. Nothing errors, the
dashboard keeps rendering, the numbers just quietly stop being right. Machines
age, resin suppliers change, seasons shift ambient temperature, operators
change setpoints.

Two complementary tests, because they catch different things:

  PSI (Population Stability Index)
      Bins the training distribution and measures how much probability mass
      has moved between bins. Industry-standard in credit risk, interpretable,
      and stable on small samples.
          < 0.10  stable
          0.10-0.25  moderate shift -- monitor
          > 0.25  significant shift -- retrain

  KS (Kolmogorov-Smirnov)
      Compares the full empirical distributions and returns a p-value. More
      sensitive to shape changes PSI's binning can hide.

PSI is the headline because it is interpretable without statistics; KS is the
check that catches what binning misses.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

PSI_STABLE = 0.10
PSI_SIGNIFICANT = 0.25
KS_ALPHA = 0.01
N_BINS = 10
EPSILON = 1e-6  # keeps empty bins from producing infinite PSI


@dataclass
class FeatureDrift:
    feature: str
    label: str
    psi: float
    ks_statistic: float
    ks_pvalue: float
    baseline_mean: float
    current_mean: float
    mean_shift_pct: float

    @property
    def status(self) -> str:
        if self.psi >= PSI_SIGNIFICANT:
            return "significant"
        if self.psi >= PSI_STABLE:
            return "moderate"
        return "stable"

    @property
    def ks_significant(self) -> bool:
        return self.ks_pvalue < KS_ALPHA


@dataclass
class DriftReport:
    features: list[FeatureDrift] = field(default_factory=list)
    n_baseline: int = 0
    n_current: int = 0

    @property
    def max_psi(self) -> float:
        return max((f.psi for f in self.features), default=0.0)

    @property
    def drifted(self) -> list[FeatureDrift]:
        return [f for f in self.features if f.status != "stable"]

    @property
    def should_retrain(self) -> bool:
        """Retrain when any feature shifts significantly, or when several shift
        moderately at once -- the second case is a slow regime change that no
        single feature would flag."""
        significant = [f for f in self.features if f.status == "significant"]
        moderate = [f for f in self.features if f.status == "moderate"]
        return bool(significant) or len(moderate) >= 3

    @property
    def verdict(self) -> str:
        if not self.features:
            return "no data"
        if self.should_retrain:
            return "retrain"
        if self.drifted:
            return "monitor"
        return "stable"

    def summary(self) -> str:
        return (
            f"max PSI {self.max_psi:.3f} across {len(self.features)} features; "
            f"{len(self.drifted)} drifted -> {self.verdict}"
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Feature": f.label,
                    "PSI": round(f.psi, 4),
                    "Status": f.status,
                    "KS p-value": round(f.ks_pvalue, 4),
                    "Baseline mean": round(f.baseline_mean, 2),
                    "Current mean": round(f.current_mean, 2),
                    "Shift %": round(f.mean_shift_pct, 1),
                }
                for f in sorted(self.features, key=lambda x: -x.psi)
            ]
        )


def population_stability_index(
    baseline: np.ndarray, current: np.ndarray, n_bins: int = N_BINS
) -> float:
    """PSI between two samples.

    Bin edges come from the BASELINE quantiles, not the combined data --
    otherwise the bins move with the drift and mask it.
    """
    baseline = np.asarray(baseline, dtype=float)
    current = np.asarray(current, dtype=float)
    baseline = baseline[np.isfinite(baseline)]
    current = current[np.isfinite(current)]
    if len(baseline) < n_bins or len(current) == 0:
        return 0.0

    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.unique(np.percentile(baseline, quantiles))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf

    base_counts, _ = np.histogram(baseline, bins=edges)
    curr_counts, _ = np.histogram(current, bins=edges)

    base_pct = base_counts / max(base_counts.sum(), 1)
    curr_pct = curr_counts / max(curr_counts.sum(), 1)

    base_pct = np.clip(base_pct, EPSILON, None)
    curr_pct = np.clip(curr_pct, EPSILON, None)

    return float(np.sum((curr_pct - base_pct) * np.log(curr_pct / base_pct)))


def detect_drift(
    baseline: pd.DataFrame,
    current: pd.DataFrame,
    features: list[str],
    labels: dict[str, str] | None = None,
) -> DriftReport:
    """Compare a current window against the training baseline."""
    labels = labels or {}
    report = DriftReport(n_baseline=len(baseline), n_current=len(current))

    for feature in features:
        if feature not in baseline.columns or feature not in current.columns:
            continue
        b = baseline[feature].dropna().to_numpy(dtype=float)
        c = current[feature].dropna().to_numpy(dtype=float)
        if len(b) < N_BINS or len(c) < 2:
            continue

        psi = population_stability_index(b, c)
        ks_stat, ks_p = stats.ks_2samp(b, c)
        b_mean, c_mean = float(b.mean()), float(c.mean())
        shift = ((c_mean - b_mean) / b_mean * 100) if b_mean else 0.0

        report.features.append(
            FeatureDrift(
                feature=feature,
                label=labels.get(feature, feature),
                psi=psi,
                ks_statistic=float(ks_stat),
                ks_pvalue=float(ks_p),
                baseline_mean=b_mean,
                current_mean=c_mean,
                mean_shift_pct=shift,
            )
        )
    return report


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {
            "stable_sensor": rng.normal(100, 10, 4000),
            "shifting_sensor": rng.normal(50, 5, 4000),
            "widening_sensor": rng.normal(20, 2, 4000),
        }
    )
    # Three regimes: unchanged, mean shift, variance shift.
    curr = pd.DataFrame(
        {
            "stable_sensor": rng.normal(100, 10, 1500),
            "shifting_sensor": rng.normal(58, 5, 1500),
            "widening_sensor": rng.normal(20, 6, 1500),
        }
    )
    report = detect_drift(base, curr, list(base.columns))
    print("=" * 68)
    print("DRIFT DETECTION -- synthetic control")
    print("=" * 68)
    print(report.to_frame().to_string(index=False))
    print(f"\n  {report.summary()}")
    print(f"  should_retrain = {report.should_retrain}")
    print("\n  Expected: stable_sensor stable; the other two flagged.")
