"""Statistical schema profiling.

Looks at an arbitrary table of machine data and works out what each column IS,
using nothing but the data itself. No domain knowledge, no LLM, no assumptions
about what kind of machine produced it.

This is the foundation of the universal pipeline: whatever a language model
later infers about MEANING, this establishes STRUCTURE -- and structure is what
the analytics actually need.

Roles a column can take:

    IDENTIFIER   unique per row; a key, not a measurement
    TIMESTAMP    parseable as time
    ENTITY       a machine / unit / asset id -- repeats, moderate cardinality
    LABEL        binary or near-binary outcome; the thing to predict
    SENSOR       numeric measurement that varies
    CATEGORICAL  low-cardinality text
    CONSTANT     never changes; carries no information
    IGNORED      too sparse or too degenerate to use

Getting these wrong is expensive. Treat a machine id as a sensor and the model
learns "machine 7 fails a lot" instead of learning physics. Treat the label as
a feature and you get perfect, meaningless scores.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum

import numpy as np
import pandas as pd


class Role(str, Enum):
    IDENTIFIER = "identifier"
    TIMESTAMP = "timestamp"
    ENTITY = "entity"
    LABEL = "label"
    SENSOR = "sensor"
    CATEGORICAL = "categorical"
    CONSTANT = "constant"
    IGNORED = "ignored"


# A column unique on more than this share of rows is a key, not a measurement.
IDENTIFIER_UNIQUENESS = 0.95
# Entity ids repeat: many rows per machine, but not hundreds of machines.
ENTITY_MAX_CARDINALITY = 200
ENTITY_MIN_REPEATS = 3
# Above this share missing, a column cannot be relied on.
MAX_MISSING = 0.60
# Categorical if few distinct values relative to row count.
CATEGORICAL_MAX_CARDINALITY = 30

ENTITY_NAME_HINTS = [
    "machine", "asset", "equipment", "unit", "device", "line", "id",
    "serial", "tag", "station", "cell", "engine", "pump", "motor",
]
LABEL_NAME_HINTS = [
    "fail", "failure", "fault", "broken", "breakdown", "target", "label",
    "status", "anomaly", "defect", "alarm", "trip", "down", "stop", "class",
    "y", "outcome", "event",
]
TIME_NAME_HINTS = ["time", "date", "ts", "stamp", "cycle", "hour", "day", "minute"]


def _norm(name: str) -> str:
    s = re.sub(r"\[.*?\]|\(.*?\)", " ", str(name).lower())
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def _slug(name: str) -> str:
    """A safe SQL/Python identifier derived from a column name."""
    s = _norm(name).replace(" ", "_")
    s = re.sub(r"_+", "_", s).strip("_")
    if not s or s[0].isdigit():
        s = f"col_{s}"
    return s[:60]


def _prettify(name: str) -> str:
    """A human label: 'EXT.L03.DRIVE.TORQUE_PV' -> 'Ext L03 Drive Torque Pv'."""
    words = _norm(name).split()
    return " ".join(w.upper() if len(w) <= 2 else w.capitalize() for w in words) or name


@dataclass
class ColumnProfile:
    """Everything measurable about one column."""

    name: str
    slug: str
    label: str
    role: Role
    dtype: str
    n_missing: int
    missing_rate: float
    n_unique: int
    unique_rate: float
    # Numeric only
    minimum: float | None = None
    maximum: float | None = None
    mean: float | None = None
    std: float | None = None
    p01: float | None = None
    p99: float | None = None
    skew: float | None = None
    is_binary: bool = False
    is_integer: bool = False
    top_values: list = field(default_factory=list)
    reason: str = ""

    @property
    def is_numeric(self) -> bool:
        return self.minimum is not None

    @property
    def suggested_range(self) -> tuple[float, float] | None:
        """A plausible valid range, widened beyond the observed extremes.

        Built from the 1st/99th percentiles rather than min/max so a single
        spike doesn't define the envelope, then padded so ordinary variation
        doesn't trip the range check.
        """
        if self.p01 is None or self.p99 is None:
            return None
        span = self.p99 - self.p01
        pad = max(span * 0.25, abs(self.p99) * 0.05, 1e-6)
        return (round(self.p01 - pad, 4), round(self.p99 + pad, 4))

    def describe(self) -> str:
        if self.is_numeric:
            return (
                f"{self.dtype}, range {self.minimum:,.3g}..{self.maximum:,.3g}, "
                f"mean {self.mean:,.3g}, {self.n_unique:,} distinct, "
                f"{self.missing_rate:.1%} missing"
            )
        return (
            f"{self.dtype}, {self.n_unique:,} distinct "
            f"{self.top_values[:4]}, {self.missing_rate:.1%} missing"
        )


@dataclass
class DatasetProfile:
    """The structure of an arbitrary machine dataset."""

    columns: list[ColumnProfile] = field(default_factory=list)
    n_rows: int = 0

    def by_role(self, role: Role) -> list[ColumnProfile]:
        return [c for c in self.columns if c.role is role]

    @property
    def sensors(self) -> list[ColumnProfile]:
        return self.by_role(Role.SENSOR)

    @property
    def categoricals(self) -> list[ColumnProfile]:
        return self.by_role(Role.CATEGORICAL)

    @property
    def entity(self) -> ColumnProfile | None:
        found = self.by_role(Role.ENTITY)
        return found[0] if found else None

    @property
    def timestamp(self) -> ColumnProfile | None:
        found = self.by_role(Role.TIMESTAMP)
        return found[0] if found else None

    @property
    def label(self) -> ColumnProfile | None:
        found = self.by_role(Role.LABEL)
        return found[0] if found else None

    @property
    def supervised(self) -> bool:
        return self.label is not None

    @property
    def analysable(self) -> bool:
        """Enough varying numeric channels for any of this to mean something."""
        return len(self.sensors) >= 2

    def summary(self) -> str:
        return (
            f"{self.n_rows:,} rows · {len(self.sensors)} sensors · "
            f"{len(self.categoricals)} categorical · "
            f"{'labelled' if self.supervised else 'unlabelled'}"
            f"{' · entity: ' + self.entity.name if self.entity else ''}"
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Column": c.name,
                    "Role": c.role.value,
                    "Detail": c.describe(),
                    "Why": c.reason,
                }
                for c in self.columns
            ]
        )

    def llm_digest(self) -> str:
        """A compact description for a language model to reason about.

        Deliberately includes ranges and example values -- a column called
        'TP2' is meaningless, but 'TP2, range 0.9..10.4, mean 8.9' is enough
        to guess it's a pressure reading in bar.
        """
        lines = [f"Dataset: {self.n_rows:,} rows, {len(self.columns)} columns.", ""]
        for c in self.columns:
            if c.role in (Role.IDENTIFIER, Role.CONSTANT, Role.IGNORED):
                continue
            lines.append(f"- {c.name!r} [{c.role.value}]: {c.describe()}")
        return "\n".join(lines)


def profile_dataset(df: pd.DataFrame) -> DatasetProfile:
    """Classify every column in an arbitrary machine dataset."""
    profile = DatasetProfile(n_rows=len(df))
    if df.empty:
        return profile

    for name in df.columns:
        profile.columns.append(_profile_column(df, name))

    _resolve_entity(profile, df)
    _resolve_label(profile, df)
    return profile


def _profile_column(df: pd.DataFrame, name: str) -> ColumnProfile:
    series = df[name]
    n = len(series)
    n_missing = int(series.isna().sum())
    non_null = series.dropna()
    n_unique = int(non_null.nunique())

    col = ColumnProfile(
        name=str(name),
        slug=_slug(name),
        label=_prettify(name),
        role=Role.IGNORED,
        dtype=str(series.dtype),
        n_missing=n_missing,
        missing_rate=n_missing / n if n else 1.0,
        n_unique=n_unique,
        unique_rate=n_unique / max(len(non_null), 1),
    )

    if col.missing_rate > MAX_MISSING:
        col.reason = f"{col.missing_rate:.0%} missing — too sparse to use"
        return col

    if n_unique <= 1:
        col.role = Role.CONSTANT
        col.reason = "never changes — carries no information"
        return col

    numeric = pd.to_numeric(non_null, errors="coerce")
    numeric_ratio = numeric.notna().mean() if len(non_null) else 0.0

    # --- timestamps ---------------------------------------------------
    norm = _norm(name)
    is_float = pd.api.types.is_float_dtype(series)

    if "datetime" in col.dtype:
        col.role = Role.TIMESTAMP
        col.reason = "datetime dtype"
        return col

    if any(h in norm for h in TIME_NAME_HINTS) and not is_float:
        # Only TEXT can be a formatted timestamp. pandas will happily convert a
        # float to a datetime by treating it as nanoseconds since the epoch, so
        # a duration column like "cycle_time" holding 28.4 seconds would be
        # mistaken for the time axis. That silently costs a real sensor.
        if not pd.api.types.is_numeric_dtype(series):
            parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
            if parsed.notna().mean() > 0.9:
                col.role = Role.TIMESTAMP
                col.reason = "text that parses as datetime"
                return col
        # An integer counter named 'cycle' or 'timestep' IS a time axis.
        elif "cycle" in norm or "step" in norm or "index" in norm:
            if bool((non_null.astype(float) % 1 == 0).all()):
                col.role = Role.TIMESTAMP
                col.reason = "integer counter — treated as the time axis"
                return col

    # --- numeric ------------------------------------------------------
    if numeric_ratio > 0.9:
        col.minimum = float(numeric.min())
        col.maximum = float(numeric.max())
        col.mean = float(numeric.mean())
        col.std = float(numeric.std())
        col.p01 = float(numeric.quantile(0.01))
        col.p99 = float(numeric.quantile(0.99))
        col.skew = float(numeric.skew()) if len(numeric) > 2 else 0.0
        col.is_integer = bool((numeric.dropna() % 1 == 0).all())
        col.is_binary = n_unique == 2 and set(numeric.dropna().unique()) <= {0, 1}
        col.top_values = [float(v) for v in numeric.value_counts().head(5).index]

        if col.is_binary:
            # Could be a label or a flag. Decided later, in context.
            col.role = Role.LABEL
            col.reason = "binary 0/1 — candidate outcome"
            return col

        # A small integer set with an outcome-sounding name is a multi-class
        # label -- quality grades, severity levels, fault classes. Leaving it as
        # a sensor feeds the answer straight into the model.
        if (
            col.is_integer
            and 2 < n_unique <= 10
            and any(h in norm for h in LABEL_NAME_HINTS)
        ):
            col.role = Role.LABEL
            col.reason = f"{n_unique} ordered classes with an outcome-like name"
            return col

        if col.unique_rate > IDENTIFIER_UNIQUENESS and col.is_integer:
            col.role = Role.IDENTIFIER
            col.reason = f"unique on {col.unique_rate:.0%} of rows — a key, not a measurement"
            return col

        if col.std is not None and col.std < 1e-12:
            col.role = Role.CONSTANT
            col.reason = "zero variance"
            return col

        # An integer column with few distinct values that repeat heavily is
        # more likely a machine id than a measurement.
        if (
            col.is_integer
            and n_unique <= ENTITY_MAX_CARDINALITY
            and len(non_null) / n_unique >= ENTITY_MIN_REPEATS
            and any(h in norm for h in ENTITY_NAME_HINTS)
        ):
            col.role = Role.ENTITY
            col.reason = f"{n_unique} repeating values and an id-like name"
            return col

        col.role = Role.SENSOR
        col.reason = "continuous numeric measurement"
        return col

    # --- text ---------------------------------------------------------
    col.top_values = [str(v) for v in non_null.value_counts().head(5).index]

    if col.unique_rate > IDENTIFIER_UNIQUENESS:
        col.role = Role.IDENTIFIER
        col.reason = f"unique on {col.unique_rate:.0%} of rows"
        return col

    if n_unique == 2:
        col.role = Role.LABEL
        col.reason = f"two distinct values {col.top_values} — candidate outcome"
        return col

    if n_unique <= CATEGORICAL_MAX_CARDINALITY:
        if any(h in norm for h in ENTITY_NAME_HINTS) and len(non_null) / n_unique >= ENTITY_MIN_REPEATS:
            col.role = Role.ENTITY
            col.reason = f"{n_unique} repeating values and an id-like name"
        else:
            col.role = Role.CATEGORICAL
            col.reason = f"{n_unique} distinct text values"
        return col

    col.role = Role.IGNORED
    col.reason = f"{n_unique:,} distinct text values — too high-cardinality to model"
    return col


def _resolve_entity(profile: DatasetProfile, df: pd.DataFrame) -> None:
    """Keep at most one entity column; demote the rest."""
    entities = profile.by_role(Role.ENTITY)
    if len(entities) <= 1:
        return
    # Prefer the one whose name most strongly signals an asset id.
    def score(c: ColumnProfile) -> tuple:
        norm = _norm(c.name)
        strong = sum(1 for h in ("machine", "asset", "equipment", "unit", "engine") if h in norm)
        return (strong, -c.n_unique)

    keep = max(entities, key=score)
    for c in entities:
        if c is not keep:
            c.role = Role.CATEGORICAL
            c.reason = "demoted — another column is a better asset identifier"


def _resolve_label(profile: DatasetProfile, df: pd.DataFrame) -> None:
    """Choose one label from the candidates, or none.

    Preference order: an explicit failure-sounding name, then any binary column
    with a plausible minority class. A binary column that is 50/50 is more
    likely a setting than an outcome -- failures are rare.
    """
    candidates = profile.by_role(Role.LABEL)
    if not candidates:
        return

    def score(c: ColumnProfile) -> tuple:
        norm = _norm(c.name)
        named = any(h in norm for h in LABEL_NAME_HINTS)
        multiclass = c.n_unique > 2          # an explicit grade scale is strong evidence
        rarity = 0.0
        series = df[c.name].dropna()
        if len(series):
            counts = series.value_counts(normalize=True)
            rarity = float(counts.min()) if len(counts) > 1 else 0.5
        imbalanced = rarity < 0.35
        return (named, multiclass, imbalanced, -rarity)

    best = max(candidates, key=score)
    named = any(h in _norm(best.name) for h in LABEL_NAME_HINTS)

    for c in candidates:
        if c is best and (named or len(candidates) == 1):
            c.role = Role.LABEL
            c.reason = "selected as the outcome to predict"
        else:
            # A binary column that isn't the outcome is still useful as a flag.
            c.role = Role.CATEGORICAL
            c.reason = "binary flag — not selected as the outcome"


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 800

    datasets = {
        "AI4I extrusion": pd.DataFrame({
            "UDI": range(1, n + 1), "Product ID": [f"L{i}" for i in range(n)],
            "Type": rng.choice(["L", "M", "H"], n),
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": (rng.random(n) < 0.04).astype(int),
        }),
        "Azure PdM (compressor-ish)": pd.DataFrame({
            "datetime": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
            "machineID": rng.integers(1, 20, n),
            "volt": rng.normal(170, 15, n), "rotate": rng.normal(450, 50, n),
            "pressure": rng.normal(100, 11, n), "vibration": rng.normal(40, 5, n),
        }),
        "MetroPT air compressor": pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="s").astype(str),
            "TP2": rng.normal(1, 0.5, n), "TP3": rng.normal(9, 0.5, n),
            "H1": rng.normal(8, 2, n), "DV_pressure": rng.normal(0, 0.1, n),
            "Oil_temperature": rng.normal(65, 5, n),
            "Motor_current": rng.normal(4, 2, n),
            "COMP": (rng.random(n) < 0.1).astype(int),
        }),
        "NASA turbofan": pd.DataFrame({
            "unit": rng.integers(1, 30, n), "cycle": rng.integers(1, 300, n),
            **{f"sensor_{i}": rng.normal(500 + i * 10, 5, n) for i in range(1, 8)},
            "setting_1": rng.normal(0, 0.002, n),
        }),
        "Pump sensors": pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="min").astype(str),
            **{f"sensor_{i:02d}": rng.normal(50, 10, n) for i in range(6)},
            "machine_status": rng.choice(["NORMAL", "BROKEN"], n, p=[0.95, 0.05]),
        }),
    }

    for name, df in datasets.items():
        p = profile_dataset(df)
        print("=" * 86)
        print(f"{name}   ->   {p.summary()}   analysable={p.analysable}")
        print("=" * 86)
        print(p.to_frame().to_string(index=False))
        print()
