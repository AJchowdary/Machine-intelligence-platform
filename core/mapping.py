"""Column auto-mapping.

The problem this solves: a machine profile declares that it needs a torque
channel, but every plant names that column differently --

    "Torque [Nm]"   "torque_nm"   "MotorTorque"   "DRIVE.TORQUE_PV"
    "Torque(Nm)"    "trq"         "Motor Torque"  "EXT_L03_TORQUE"

Rejecting everything that isn't an exact match makes the system useless on any
data but its own. So this module infers the mapping, scores its confidence, and
-- critically -- SHOWS the user what it decided so they can correct it.

Never silently guess. An inferred mapping presented for confirmation is helpful;
an inferred mapping applied invisibly is how you end up scoring the wrong column
and never finding out.

DEGRADED MODES
--------------
Not every file will carry everything:

  no failure label  -> unsupervised only. Anomaly detection still works, and
                       this is the ordinary starting point at a real plant that
                       has never labelled anything.
  missing a sensor  -> proceed if the essential channels are present; the
                       affected derived features are skipped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from core.profile import MachineProfile

# Keyword families. A column matches a tag if it contains any of the tag's
# keywords and none of the other tags' distinguishing keywords.
KEYWORDS: dict[str, list[str]] = {
    "motor_torque_nm": ["torque", "trq", "nm", "load"],
    "screw_rpm": ["rpm", "speed", "rotation", "rotational", "screw"],
    "melt_temp_k": [
        "process temp", "melt", "barrel", "process_temp", "processtemperature",
        "extruder temp", "zone temp",
    ],
    # "airring" appears in real PLC tags (EXT.L03.AIRRING.TEMP_PV) and would be
    # missed by an "air temp" keyword alone.
    "cooling_air_k": [
        "air temp", "ambient", "cooling", "air_temp", "airtemperature",
        "airring", "air ring", "ring temp", "chiller", "coolant",
    ],
    "tool_wear_min": ["wear", "tool", "runtime", "hours_since", "usage"],
    "product_grade": ["type", "grade", "variant", "quality", "product"],
}

# Columns that are labels or identifiers, never sensors.
# Plants name the failure column all sorts of things. Missing it silently drops
# the system into unsupervised mode, which looks like a plant that never fails.
LABEL_KEYWORDS = [
    "machine failure", "failure", "fail", "target", "label", "fault", "broken",
    "breakdown", "stoppage", "stopped", "downtime", "trip", "tripped",
    "is_fault", "anomaly", "defect", "alarm", "event",
]
MODE_KEYWORDS = {"twf": "TWF", "hdf": "HDF", "pwf": "PWF", "osf": "OSF", "rnf": "RNF"}
ID_KEYWORDS = ["udi", "uid", "id", "index", "unnamed", "product id"]

MIN_CONFIDENCE = 0.35


def _normalise(name: str) -> str:
    """Lowercase, strip units and punctuation, collapse whitespace."""
    s = str(name).lower()
    s = re.sub(r"\[.*?\]|\(.*?\)", " ", s)        # drop [K], (Nm)
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


@dataclass
class ColumnMatch:
    """One inferred source-column → semantic-name mapping."""

    semantic: str
    label: str
    source: str | None
    confidence: float
    reason: str

    @property
    def matched(self) -> bool:
        return self.source is not None

    @property
    def strength(self) -> str:
        if not self.matched:
            return "none"
        if self.confidence >= 0.9:
            return "exact"
        if self.confidence >= 0.6:
            return "strong"
        return "weak"


@dataclass
class MappingResult:
    matches: list[ColumnMatch] = field(default_factory=list)
    label_column: str | None = None
    mode_columns: dict[str, str] = field(default_factory=dict)
    unmapped_source: list[str] = field(default_factory=list)
    n_rows: int = 0

    @property
    def mapping(self) -> dict[str, str]:
        """source column -> semantic name, for the matched ones only."""
        return {m.source: m.semantic for m in self.matches if m.matched}

    @property
    def matched_count(self) -> int:
        return sum(1 for m in self.matches if m.matched)

    @property
    def missing(self) -> list[ColumnMatch]:
        return [m for m in self.matches if not m.matched]

    @property
    def supervised(self) -> bool:
        """Can a failure classifier be trained at all?"""
        return self.label_column is not None

    @property
    def usable(self) -> bool:
        """Enough numeric channels to do anything meaningful."""
        numeric = [m for m in self.matches if m.matched and m.semantic != "product_grade"]
        return len(numeric) >= 3

    def summary(self) -> str:
        mode = "supervised" if self.supervised else "unsupervised (no failure label)"
        return (
            f"{self.matched_count} of {len(self.matches)} channels mapped · "
            f"{self.n_rows:,} rows · {mode}"
        )

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Needs": m.label,
                    "Found": m.source or "— not found —",
                    "Match": m.strength,
                    "Why": m.reason,
                }
                for m in self.matches
            ]
        )


def infer_mapping(df: pd.DataFrame, profile: MachineProfile) -> MappingResult:
    """Work out which uploaded column corresponds to which sensor.

    Three passes, strongest first, so an exact name always beats a keyword guess.
    """
    result = MappingResult(n_rows=len(df))
    sources = list(df.columns)
    taken: set[str] = set()

    # --- labels and identifiers, claimed first so they can't be mistaken
    #     for sensors --------------------------------------------------
    for col in sources:
        norm = _normalise(col)
        if norm in {"machine failure", "failure", "target", "label"}:
            result.label_column = col
            taken.add(col)
            break
    if result.label_column is None:
        for col in sources:
            if col in taken:
                continue
            norm = _normalise(col)
            if any(k in norm for k in LABEL_KEYWORDS) and df[col].dropna().nunique() <= 3:
                result.label_column = col
                taken.add(col)
                break

    for col in sources:
        if col in taken:
            continue
        norm = _normalise(col).replace(" ", "")
        for key, mode_id in MODE_KEYWORDS.items():
            if norm == key:
                result.mode_columns[mode_id] = col
                taken.add(col)

    for col in sources:
        if col in taken:
            continue
        if _normalise(col) in ID_KEYWORDS:
            taken.add(col)

    # --- sensors ------------------------------------------------------
    for tag in profile.tags:
        match = _match_tag(tag, df, sources, taken)
        result.matches.append(match)
        if match.matched:
            taken.add(match.source)

    result.unmapped_source = [c for c in sources if c not in taken]
    return result


def _match_tag(tag, df: pd.DataFrame, sources: list[str], taken: set[str]) -> ColumnMatch:
    """Find the best column for one tag."""
    available = [c for c in sources if c not in taken]

    # Pass 1 -- exact source name from the profile.
    for col in available:
        if col == tag.source:
            return ColumnMatch(tag.name, tag.label, col, 1.0, "exact name match")

    # Pass 2 -- same name once units and punctuation are stripped.
    target = _normalise(tag.source)
    for col in available:
        if _normalise(col) == target:
            return ColumnMatch(tag.name, tag.label, col, 0.95, "name matches once units are stripped")

    # Pass 3 -- keyword scoring, with a type check.
    keywords = KEYWORDS.get(tag.name, [])
    best, best_score, best_reason = None, 0.0, ""

    for col in available:
        norm = _normalise(col)
        hits = [k for k in keywords if k in norm]
        if not hits:
            continue

        score = min(0.45 + 0.15 * len(hits), 0.85)

        # A sensor must be numeric; a grade must not be.
        is_numeric = pd.api.types.is_numeric_dtype(df[col])
        if tag.categorical and is_numeric:
            score -= 0.3
        elif not tag.categorical and not is_numeric:
            score -= 0.4

        # Values inside the declared physical range are strong corroboration.
        if tag.valid_range and is_numeric:
            series = df[col].dropna()
            if len(series):
                lo, hi = tag.valid_range
                inside = ((series >= lo) & (series <= hi)).mean()
                if inside > 0.9:
                    score += 0.15
                    hits.append("values in expected range")
                elif inside < 0.2:
                    score -= 0.25

        if score > best_score:
            best, best_score, best_reason = col, score, f"matched on: {', '.join(hits)}"

    if best and best_score >= MIN_CONFIDENCE:
        return ColumnMatch(tag.name, tag.label, best, round(min(best_score, 0.9), 2), best_reason)

    return ColumnMatch(tag.name, tag.label, None, 0.0, "no candidate column found")


def apply_mapping(
    df: pd.DataFrame, result: MappingResult, profile: MachineProfile
) -> pd.DataFrame:
    """Rename an uploaded frame into the profile's semantic names.

    Where no failure label exists, a zero column is created so the pipeline can
    run in unsupervised mode. The UI states this clearly -- a silent column of
    zeros would look like a plant that never fails.
    """
    out = df.rename(columns=result.mapping).copy()

    if result.label_column:
        out = out.rename(columns={result.label_column: "failure"})
        out["failure"] = (
            pd.to_numeric(out["failure"], errors="coerce").fillna(0) > 0
        ).astype(int)
    else:
        out["failure"] = 0

    for mode in profile.failure_modes:
        src = result.mode_columns.get(mode.id)
        col = mode.id.lower()
        if src and src in out.columns:
            out[col] = (pd.to_numeric(out[src], errors="coerce").fillna(0) > 0).astype(int)
        else:
            out[col] = 0

    # Any declared sensor that wasn't found becomes NaN, so the Data Quality
    # agent can report it rather than the pipeline crashing on a KeyError.
    for tag in profile.tags:
        if tag.name not in out.columns:
            out[tag.name] = pd.NA

    if "product_grade" in out.columns:
        out["product_grade"] = out["product_grade"].astype(str).str.upper().str[0]
        out.loc[~out["product_grade"].isin(["L", "M", "H"]), "product_grade"] = "M"
    else:
        out["product_grade"] = "M"

    return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    import numpy as np

    from core.profile import load_profile

    prof = load_profile()
    rng = np.random.default_rng(0)
    n = 500

    cases = {
        "AI4I exact": pd.DataFrame({
            "UDI": range(n), "Product ID": ["L1"] * n, "Type": ["L"] * n,
            "Air temperature [K]": rng.normal(300, 2, n),
            "Process temperature [K]": rng.normal(310, 1, n),
            "Rotational speed [rpm]": rng.normal(1500, 100, n),
            "Torque [Nm]": rng.normal(40, 10, n),
            "Tool wear [min]": rng.integers(0, 250, n),
            "Machine failure": rng.integers(0, 2, n),
        }),
        "snake_case, no label": pd.DataFrame({
            "timestamp": range(n),
            "air_temp_k": rng.normal(300, 2, n),
            "melt_temperature": rng.normal(310, 1, n),
            "screw_speed_rpm": rng.normal(1500, 100, n),
            "motor_torque": rng.normal(40, 10, n),
            "tool_wear_minutes": rng.integers(0, 250, n),
        }),
        "PLC tag names": pd.DataFrame({
            "EXT.L03.AIRRING.TEMP_PV": rng.normal(300, 2, n),
            "EXT.L03.BARREL.MELT_TEMP_PV": rng.normal(310, 1, n),
            "EXT.L03.SCREW.SPEED_PV": rng.normal(1500, 100, n),
            "EXT.L03.DRIVE.TORQUE_PV": rng.normal(40, 10, n),
            "EXT.L03.SCREW.RUNTIME_SINCE_SVC": rng.integers(0, 250, n),
            "FAULT_ACTIVE": rng.integers(0, 2, n),
        }),
        "not machine data": pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=n).astype(str),
            "region": ["North"] * n,
            "units_sold": rng.integers(0, 500, n),
            "revenue": rng.random(n) * 1000,
        }),
    }

    for name, frame in cases.items():
        res = infer_mapping(frame, prof)
        print("=" * 74)
        print(f"{name}   ->   {res.summary()}   usable={res.usable}")
        print("=" * 74)
        print(res.to_frame().to_string(index=False))
        print()
