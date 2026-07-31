"""Data Quality Agent.

Runs first, and has the authority to stop the pipeline.

Gartner attributes ~85% of AI project failures to data quality, and the
specific diagnosis for predictive maintenance pilots is that they are validated
on a clean static extract and then meet a messy production stream. An agent
that silently scores garbage is worse than one that refuses, because the
scores look plausible.

Deterministic core: every check below is arithmetic. The LLM's role is to
explain findings in plain language, not to decide them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd

from core.profile import MachineProfile


class Verdict(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


SEVERITY_ORDER = {Verdict.PASS: 0, Verdict.WARN: 1, Verdict.FAIL: 2}


@dataclass
class Check:
    """One quality check."""

    name: str
    verdict: Verdict
    detail: str
    metric: float | None = None
    affected_rows: int = 0

    @property
    def icon(self) -> str:
        return {Verdict.PASS: "PASS", Verdict.WARN: "WARN", Verdict.FAIL: "FAIL"}[self.verdict]


@dataclass
class QualityReport:
    checks: list[Check] = field(default_factory=list)
    rows: int = 0
    columns: int = 0

    @property
    def verdict(self) -> Verdict:
        """Worst verdict across all checks."""
        if not self.checks:
            return Verdict.PASS
        return max((c.verdict for c in self.checks), key=lambda v: SEVERITY_ORDER[v])

    @property
    def can_proceed(self) -> bool:
        """A FAIL blocks scoring. A WARN annotates it."""
        return self.verdict != Verdict.FAIL

    @property
    def counts(self) -> dict[str, int]:
        return {
            v.value: sum(1 for c in self.checks if c.verdict is v)
            for v in (Verdict.PASS, Verdict.WARN, Verdict.FAIL)
        }

    def failures(self) -> list[Check]:
        return [c for c in self.checks if c.verdict is Verdict.FAIL]

    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.verdict is Verdict.WARN]

    def summary_line(self) -> str:
        c = self.counts
        return (
            f"{self.rows:,} rows, {self.columns} columns -- "
            f"{c['pass']} passed, {c['warn']} warnings, {c['fail']} failures"
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Check": c.name,
                    "Result": c.icon,
                    "Detail": c.detail,
                    "Rows affected": c.affected_rows,
                }
                for c in self.checks
            ]
        )


class DataQualityAgent:
    """Profiles and validates a dataset before anything is allowed to score it."""

    name = "Data Quality"

    # A sensor stuck at one value is a dead transmitter, not a stable process.
    STUCK_SENSOR_THRESHOLD = 0.30
    # Above this share of out-of-range readings, calibration is suspect.
    RANGE_FAIL_THRESHOLD = 0.05
    RANGE_WARN_THRESHOLD = 0.001
    MISSING_FAIL_THRESHOLD = 0.10
    MISSING_WARN_THRESHOLD = 0.0

    def __init__(self, profile: MachineProfile):
        self.profile = profile

    def run(self, df: pd.DataFrame) -> QualityReport:
        report = QualityReport(rows=len(df), columns=len(df.columns))

        if df.empty:
            report.checks.append(
                Check("Dataset not empty", Verdict.FAIL, "No rows supplied.")
            )
            return report

        report.checks.append(self._check_schema(df))
        report.checks.extend(self._check_missing(df))
        report.checks.extend(self._check_ranges(df))
        report.checks.extend(self._check_stuck_sensors(df))
        report.checks.append(self._check_duplicates(df))
        report.checks.append(self._check_label_balance(df))
        report.checks.append(self._check_timestamps(df))
        return report

    # -- individual checks -----------------------------------------------

    def _check_schema(self, df: pd.DataFrame) -> Check:
        """Every sensor the profile declares must be present."""
        expected = self.profile.sensor_columns
        missing = [c for c in expected if c not in df.columns]
        if missing:
            return Check(
                "Schema completeness",
                Verdict.FAIL,
                f"Missing required sensor column(s): {', '.join(missing)}. "
                f"Check the tag mapping in the machine profile.",
            )
        return Check(
            "Schema completeness",
            Verdict.PASS,
            f"All {len(expected)} sensor channels present.",
        )

    def _check_missing(self, df: pd.DataFrame) -> list[Check]:
        out: list[Check] = []
        for col in self.profile.sensor_columns:
            if col not in df.columns:
                continue
            n_missing = int(df[col].isna().sum())
            share = n_missing / len(df)
            label = self.profile.label_for(col)
            if share > self.MISSING_FAIL_THRESHOLD:
                verdict, detail = Verdict.FAIL, f"{share:.1%} of readings missing -- too sparse to score."
            elif n_missing > 0:
                verdict, detail = Verdict.WARN, f"{n_missing:,} missing readings ({share:.2%}); will be imputed."
            else:
                continue  # clean columns don't need a row each
            out.append(Check(f"Completeness: {label}", verdict, detail, share, n_missing))

        if not out:
            out.append(Check("Completeness", Verdict.PASS, "No missing values in any sensor channel."))
        return out

    def _check_ranges(self, df: pd.DataFrame) -> list[Check]:
        """Readings outside the physically plausible envelope declared in the profile."""
        out: list[Check] = []
        for tag in self.profile.numeric_tags:
            if tag.valid_range is None or tag.name not in df.columns:
                continue
            lo, hi = tag.valid_range
            series = df[tag.name].dropna()
            if series.empty:
                continue
            outside = int(((series < lo) | (series > hi)).sum())
            share = outside / len(series)
            if share > self.RANGE_FAIL_THRESHOLD:
                verdict = Verdict.FAIL
                detail = (
                    f"{share:.1%} of readings outside {lo}-{hi} {tag.unit or ''}. "
                    f"Observed {series.min():.1f}-{series.max():.1f}. Suspect miscalibration or wrong tag mapping."
                )
            elif share > self.RANGE_WARN_THRESHOLD:
                verdict = Verdict.WARN
                detail = (
                    f"{outside:,} readings ({share:.2%}) outside {lo}-{hi} {tag.unit or ''}. "
                    f"Observed {series.min():.1f}-{series.max():.1f}."
                )
            else:
                continue
            out.append(Check(f"Range: {tag.label}", verdict, detail, share, outside))

        if not out:
            out.append(Check("Sensor ranges", Verdict.PASS, "All readings within expected physical envelopes."))
        return out

    def _check_stuck_sensors(self, df: pd.DataFrame) -> list[Check]:
        """A transmitter repeating one value is dead, not stable.

        This is the check most likely to catch a genuine production problem,
        and the one most often omitted.
        """
        out: list[Check] = []
        for col in self.profile.sensor_columns:
            if col not in df.columns:
                continue
            series = df[col].dropna()
            if len(series) < 20:
                continue
            top_share = series.value_counts(normalize=True).iloc[0]
            if top_share > self.STUCK_SENSOR_THRESHOLD:
                mode_value = series.value_counts().index[0]
                out.append(
                    Check(
                        f"Sensor liveness: {self.profile.label_for(col)}",
                        Verdict.WARN,
                        f"{top_share:.0%} of readings are the same value ({mode_value}). "
                        f"Possible stuck transmitter or frozen tag.",
                        float(top_share),
                        int(top_share * len(series)),
                    )
                )
        if not out:
            out.append(Check("Sensor liveness", Verdict.PASS, "No stuck or frozen sensor channels detected."))
        return out

    def _check_duplicates(self, df: pd.DataFrame) -> Check:
        cols = [c for c in self.profile.sensor_columns if c in df.columns]
        if not cols:
            return Check("Duplicate readings", Verdict.PASS, "Not applicable.")
        n_dupes = int(df.duplicated(subset=cols).sum())
        share = n_dupes / len(df)
        if share > 0.05:
            return Check(
                "Duplicate readings", Verdict.WARN,
                f"{n_dupes:,} duplicate sensor rows ({share:.1%}). May indicate a repeated historian export.",
                share, n_dupes,
            )
        return Check("Duplicate readings", Verdict.PASS, f"{n_dupes:,} exact duplicates ({share:.2%}) -- within tolerance.")

    def _check_label_balance(self, df: pd.DataFrame) -> Check:
        """Failure labels are what make supervised prediction possible."""
        if "failure" not in df.columns:
            return Check(
                "Failure labels", Verdict.WARN,
                "No failure label column. Supervised prediction unavailable -- "
                "anomaly detection only.",
            )
        n_pos = int(df["failure"].sum())
        rate = n_pos / len(df)
        if n_pos == 0:
            # NOT a failure. Most plants have never labelled a breakdown, and
            # unsupervised anomaly detection works without labels. Refusing here
            # would reject the most common real-world starting point.
            return Check(
                "Failure labels", Verdict.WARN,
                "No failure labels present. Running in UNSUPERVISED mode -- "
                "anomaly detection only. Failure prediction, mode classification "
                "and cost-based prioritisation are unavailable until labels exist.",
            )
        if n_pos < 30:
            return Check(
                "Failure labels", Verdict.WARN,
                f"Only {n_pos} failures ({rate:.2%}). Too few for reliable supervised learning; treat predictions as indicative.",
                rate, n_pos,
            )
        return Check(
            "Failure labels", Verdict.PASS,
            f"{n_pos:,} failures in {len(df):,} observations ({rate:.2%}). "
            f"Heavily imbalanced -- models must be weighted and evaluated on recall, not accuracy.",
            rate, n_pos,
        )

    def _check_timestamps(self, df: pd.DataFrame) -> Check:
        if "ts" not in df.columns:
            return Check("Timestamps", Verdict.WARN, "No timestamp column -- trend analysis unavailable.")
        ts = pd.to_datetime(df["ts"], format="mixed", errors="coerce")
        n_bad = int(ts.isna().sum())
        if n_bad:
            return Check("Timestamps", Verdict.WARN, f"{n_bad:,} unparseable timestamps.", None, n_bad)
        span_h = (ts.max() - ts.min()).total_seconds() / 3600
        return Check(
            "Timestamps", Verdict.PASS,
            f"{ts.min():%Y-%m-%d %H:%M} to {ts.max():%Y-%m-%d %H:%M} ({span_h:,.0f} hours).",
        )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_telemetry
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    data = get_telemetry(db_path=db)

    agent = DataQualityAgent(prof)
    rep = agent.run(data)

    print("=" * 78)
    print(f"DATA QUALITY AGENT -- {rep.summary_line()}")
    print("=" * 78)
    for check in rep.checks:
        print(f"  [{check.icon}] {check.name}")
        print(f"         {check.detail}")
    print("-" * 78)
    print(f"  VERDICT: {rep.verdict.value.upper()}   can_proceed={rep.can_proceed}")

    print("\n--- negative control: corrupted input ---")
    bad = data.copy()
    bad.loc[bad.index[:500], "motor_torque_nm"] = 999.0   # out of range
    bad.loc[bad.index[:2000], "melt_temp_k"] = np.nan     # 20% missing
    bad["screw_rpm"] = 1500                               # stuck sensor
    bad_report = agent.run(bad)
    for check in bad_report.checks:
        if check.verdict is not Verdict.PASS:
            print(f"  [{check.icon}] {check.name}: {check.detail}")
    print(f"  VERDICT: {bad_report.verdict.value.upper()}   can_proceed={bad_report.can_proceed}")
