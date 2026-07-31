"""Database layer -- generic ingest and query.

The schema is GENERATED from whatever machine profile is active, so this works
for an extrusion line, an air compressor, a jet engine or a dataset nobody has
identified yet. Nothing here knows what a sensor means.

Everything downstream reads SQL rather than an in-memory DataFrame. That is
deliberate: real plant data lands in a database, so the demo should query one.
`connect()` is the only function that knows which engine -- swap it for Azure
SQL, Snowflake or HANA and nothing above it changes.

Three tables:

    dim_unit          one row per machine / asset / unit
    fact_telemetry    continuous sensor readings on a timestamp (columns vary)
    fact_fault_event  discrete fault codes with durations

Splitting continuous telemetry from discrete events is not cosmetic -- they are
different data types needing different analytics, and conflating them is a
common mistake.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from core.profile import MachineProfile, load_profile

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Overridable so the database can live outside a cloud-synced folder (iCloud and
# Dropbox hold locks that break SQLite) and so a deployment can point elsewhere.
def _default_db_path() -> Path:
    """Where the SQLite file lives.

    Order: an explicit PLANT_DB, then the repo's data/ directory, then a
    temporary directory.

    The last fallback is what makes cloud deployment work. A hosted container
    often mounts the checkout read-only, and SQLite fails on open rather than
    on write -- so the app would die at import with a permissions error that
    says nothing about the actual problem. Detect it once, here, and fall back
    somewhere writable.
    """
    explicit = os.environ.get("PLANT_DB")
    if explicit:
        return Path(explicit)

    preferred = PROJECT_ROOT / "data"
    try:
        preferred.mkdir(parents=True, exist_ok=True)
        probe = preferred / ".write_probe"
        probe.touch()
        probe.unlink()
        return preferred / "plant.db"
    except OSError:
        import tempfile

        return Path(tempfile.gettempdir()) / "plant.db"


DEFAULT_DB = _default_db_path()
DEFAULT_CSV = PROJECT_ROOT / "data" / "ai4i2020.csv"

# Interval assumed when the source has no usable timestamp.
OBSERVATION_INTERVAL_MIN = 60

# Consecutive observations flagged with the same failure mode on the same unit
# are one event, not many. A historian records a fault raised and cleared; it
# does not open a work order on every sample while the condition persists.
FAULT_COALESCE_HOURS = 8


class SchemaMismatch(ValueError):
    """Raised when a file cannot be analysed at all."""


# =====================================================================
# Connection
# =====================================================================

@contextmanager
def connect(db_path: Path | str = DEFAULT_DB) -> Iterator[sqlite3.Connection]:
    """The single place that knows we're on SQLite."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def query(sql: str, params: tuple | dict = (), db_path: Path | str = DEFAULT_DB) -> pd.DataFrame:
    """Run a parameterised read query.

    Parameterised only -- no interpolation of user or model input. The copilot
    reaches the data exclusively through fixed functions built on this, never by
    generating SQL.
    """
    with connect(db_path) as conn:
        return pd.read_sql_query(sql, conn, params=params)


# =====================================================================
# Schema generation
# =====================================================================

def build_schema_sql(profile: MachineProfile) -> str:
    """Generate CREATE TABLE statements for this profile's channels.

    Column types come from the profile, so a compressor's `oil_temperature`
    and an extruder's `motor_torque_nm` are handled identically without either
    being named in code.
    """
    sensor_cols = [f'    "{t.name}" REAL' for t in profile.numeric_tags]
    cat_cols = [f'    "{t.name}" TEXT' for t in profile.tags if t.categorical]
    derived_cols = [f'    "{f["name"]}" REAL' for f in profile.derived_features]
    mode_cols = [f'    "{m.id.lower()}" INTEGER' for m in profile.failure_modes]

    columns = ",\n".join(
        ["    obs_id INTEGER PRIMARY KEY", "    ts TEXT NOT NULL", "    func_loc TEXT NOT NULL"]
        + sensor_cols + cat_cols + derived_cols
        + ["    failure INTEGER NOT NULL"] + mode_cols
    )

    return f"""
DROP TABLE IF EXISTS dim_unit;
DROP TABLE IF EXISTS fact_telemetry;
DROP TABLE IF EXISTS fact_fault_event;
DROP TABLE IF EXISTS meta_ingest;

CREATE TABLE dim_unit (
    func_loc     TEXT PRIMARY KEY,
    plant_id     TEXT NOT NULL,
    plant_name   TEXT NOT NULL,
    area         TEXT NOT NULL,
    line_name    TEXT NOT NULL,
    equipment_id TEXT NOT NULL
);

CREATE TABLE fact_telemetry (
{columns}
);

CREATE TABLE fact_fault_event (
    event_id     INTEGER PRIMARY KEY,
    ts           TEXT NOT NULL,
    func_loc     TEXT NOT NULL,
    fault_code   TEXT NOT NULL,
    severity     TEXT NOT NULL,
    duration_min REAL NOT NULL,
    acknowledged INTEGER NOT NULL,
    is_nuisance  INTEGER NOT NULL
);

CREATE TABLE meta_ingest (key TEXT PRIMARY KEY, value TEXT);

CREATE INDEX idx_telemetry_unit_ts ON fact_telemetry(func_loc, ts);
CREATE INDEX idx_telemetry_failure ON fact_telemetry(failure);
CREATE INDEX idx_fault_unit_ts     ON fact_fault_event(func_loc, ts);
CREATE INDEX idx_fault_code        ON fact_fault_event(fault_code);
"""


# =====================================================================
# Ingest
# =====================================================================

def read_source(csv_path: Path | str | None = None) -> tuple[pd.DataFrame, str]:
    """Load a CSV, falling back to the bundled reconstruction."""
    path = Path(csv_path) if csv_path else DEFAULT_CSV
    if path.exists():
        return pd.read_csv(path), f"UCI AI4I 2020 ({path.name})"

    from data.generate_ai4i import generate_ai4i

    return generate_ai4i(), "RECONSTRUCTED from published spec -- real file not present"


def _assign_units(
    df: pd.DataFrame, profile: MachineProfile, entity_column: str | None
) -> pd.DataFrame:
    """Give every row a unit identity and a timestamp.

    When the source carries a real asset id, that is used -- machine identity is
    genuine. When it does not, rows are split into synthetic units so fleet
    views work, and the profile records that so the UI can disclose it.
    """
    df = df.copy()
    locations = profile.functional_locations()

    if entity_column and entity_column in df.columns:
        keys = df[entity_column].astype(str)
        unique = list(dict.fromkeys(keys))
        lookup = {
            k: locations[i % len(locations)]["func_loc"] for i, k in enumerate(unique)
        }
        df["func_loc"] = keys.map(lookup)
    else:
        n_units = len(locations)
        rows_each = max(len(df) // n_units, 1)
        idx = np.repeat(np.arange(n_units), rows_each)
        if len(idx) < len(df):
            idx = np.concatenate([idx, np.full(len(df) - len(idx), n_units - 1)])
        df["func_loc"] = [locations[i]["func_loc"] for i in idx[: len(df)]]

    if "ts" not in df.columns:
        start = datetime(2026, 6, 1)
        seq = df.groupby("func_loc").cumcount()
        df["ts"] = [
            (start + timedelta(minutes=int(s) * OBSERVATION_INTERVAL_MIN)).isoformat(sep=" ")
            for s in seq
        ]
    return df


def _derive_features(df: pd.DataFrame, profile: MachineProfile) -> pd.DataFrame:
    """Apply the profile's derived-feature expressions."""
    df = df.copy()
    for feature in profile.derived_features:
        try:
            df[feature["name"]] = df.eval(feature["expr"])
        except Exception:
            # A channel this feature needs is absent, or the expression is
            # invalid. Emit NaN so Data Quality can report it rather than
            # aborting the whole ingest.
            df[feature["name"]] = np.nan
    return df


def _build_fault_events(df: pd.DataFrame, profile: MachineProfile, seed: int = 11) -> pd.DataFrame:
    """Derive a discrete fault event log from the failure-mode flags.

    Where the source carries per-mode flags (as AI4I does) each becomes its own
    code. Where it only carries a single failure column, one generic code is
    emitted. Nuisance alarms are added only when the profile declares them --
    never invented for an unknown machine.
    """
    rng = np.random.default_rng(seed)
    events: list[dict] = []

    for mode in profile.failure_modes:
        col = mode.id.lower()
        if col not in df.columns or df[col].sum() == 0:
            continue
        hits = df[df[col] == 1].copy()
        if hits.empty:
            continue

        hits["_ts"] = pd.to_datetime(hits["ts"], format="mixed", errors="coerce")
        hits = hits.dropna(subset=["_ts"]).sort_values(["func_loc", "_ts"])
        gap = hits.groupby("func_loc")["_ts"].diff()
        hits = hits[gap.isna() | (gap > pd.Timedelta(hours=FAULT_COALESCE_HOURS))]

        for _, row in hits.iterrows():
            duration = float(np.clip(
                rng.normal(mode.typical_repair_hours * 60, mode.typical_repair_hours * 12), 5, None
            ))
            events.append({
                "ts": row["ts"], "func_loc": row["func_loc"],
                "fault_code": mode.fault_code, "severity": mode.severity,
                "duration_min": round(duration, 1), "acknowledged": 1, "is_nuisance": 0,
            })

    real = pd.DataFrame(events)

    # Precursors and nuisance alarms only where the profile declares them.
    for rule in profile.precursors:
        mode = next((m for m in profile.failure_modes if m.id == rule["precedes"]), None)
        if mode is None or real.empty:
            continue
        targets = real[real["fault_code"] == mode.fault_code]
        lo, hi = rule["lead_min"]
        for _, stop in targets.iterrows():
            if rng.random() > rule["probability"]:
                continue
            ts = (pd.to_datetime(stop["ts"]) - pd.Timedelta(minutes=float(rng.uniform(lo, hi)))).floor("s")
            events.append({
                "ts": ts.isoformat(sep=" "), "func_loc": stop["func_loc"],
                "fault_code": rule["code"], "severity": "medium",
                "duration_min": round(float(rng.uniform(0.5, 6.0)), 1),
                "acknowledged": int(rng.random() < 0.4), "is_nuisance": 1,
            })
        bg = int(round(rule.get("background_rate_per_1000_obs", 0) * len(df) / 1000))
        for pick in rng.integers(0, len(df), max(bg, 0)):
            events.append({
                "ts": df["ts"].iloc[pick], "func_loc": df["func_loc"].iloc[pick],
                "fault_code": rule["code"], "severity": "medium",
                "duration_min": round(float(rng.uniform(0.5, 6.0)), 1),
                "acknowledged": int(rng.random() < 0.4), "is_nuisance": 1,
            })

    for alarm in profile.nuisance_alarms:
        count = int(round(alarm["rate_per_1000_obs"] * len(df) / 1000))
        if count <= 0:
            continue
        lo, hi = alarm["duration_min"]
        for pick in rng.integers(0, len(df), count):
            events.append({
                "ts": df["ts"].iloc[pick], "func_loc": df["func_loc"].iloc[pick],
                "fault_code": alarm["code"], "severity": alarm["severity"],
                "duration_min": round(float(rng.uniform(lo, hi)), 1),
                "acknowledged": int(rng.random() < 0.35), "is_nuisance": 1,
            })

    if not events:
        return pd.DataFrame(
            columns=["ts", "func_loc", "fault_code", "severity",
                     "duration_min", "acknowledged", "is_nuisance"]
        )
    return pd.DataFrame(events).sort_values(["func_loc", "ts"]).reset_index(drop=True)


def build_database(
    csv_path: Path | str | None = None,
    db_path: Path | str = DEFAULT_DB,
    profile: MachineProfile | None = None,
    mapped: pd.DataFrame | None = None,
    provenance_override: str | None = None,
    entity_column: str | None = None,
) -> dict[str, object]:
    """Ingest a dataset under whatever profile is active.

    `mapped` takes a frame already renamed to the profile's semantic names --
    which is how an auto-profiled upload of an unknown machine gets in.
    """
    profile = profile or load_profile()

    if mapped is not None:
        df = mapped.copy()
        provenance = provenance_override or "uploaded file"
    else:
        raw, provenance = read_source(csv_path)
        df = raw.rename(columns=profile.column_map)
        df = df.rename(columns={m.source_column: m.id.lower() for m in profile.failure_modes})
        df = df.rename(columns={"Machine failure": "failure"})

    if "failure" not in df.columns:
        df["failure"] = 0
    df["failure"] = pd.to_numeric(df["failure"], errors="coerce").fillna(0).astype(int)

    # An inferred profile names its single failure mode something generic like
    # UNCL, but an uploaded file's label always lands in "failure". Zero-filling
    # the missing UNCL column left the fault log permanently empty on every
    # upload -- which silently killed the entire Faults tab (Pareto, MTTR,
    # downtime ranking) on data that plainly did contain failures.
    #
    # Seed the mode column from the label instead. Only for a single-mode
    # profile: with several modes there is no basis for deciding which one a
    # generic failure belongs to, and inventing an attribution would be worse
    # than showing none.
    single_mode = len(profile.failure_modes) == 1
    for mode in profile.failure_modes:
        col = mode.id.lower()
        if col not in df.columns:
            df[col] = df["failure"] if single_mode else 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    entity_column = entity_column or profile.hierarchy.get("from_column")
    df = _assign_units(df, profile, entity_column)
    df = _derive_features(df, profile)

    faults = _build_fault_events(df, profile)

    wanted = (
        ["ts", "func_loc"]
        + [t.name for t in profile.tags]
        + [f["name"] for f in profile.derived_features]
        + ["failure"]
        + [m.id.lower() for m in profile.failure_modes]
    )
    telemetry = df[[c for c in dict.fromkeys(wanted) if c in df.columns]].copy()

    units = pd.DataFrame(profile.functional_locations())

    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with connect(db_path) as conn:
        conn.executescript(build_schema_sql(profile))
        units.to_sql("dim_unit", conn, if_exists="append", index=False)
        telemetry.to_sql("fact_telemetry", conn, if_exists="append", index=False)
        if not faults.empty:
            faults.to_sql("fact_fault_event", conn, if_exists="append", index=False)
        conn.executemany(
            "INSERT INTO meta_ingest (key, value) VALUES (?, ?)",
            [
                ("provenance", provenance),
                ("profile_id", profile.id),
                ("profile_name", profile.name),
                ("ingested_at", datetime.now().isoformat(timespec="seconds")),
                ("disclosure", profile.disclosure),
                ("entity_column", str(entity_column)),
                ("observation_interval_min", str(OBSERVATION_INTERVAL_MIN)),
            ],
        )

    return {
        "provenance": provenance,
        "profile": profile.name,
        "units": len(units),
        "telemetry_rows": len(telemetry),
        "fault_events": len(faults),
        "real_faults": int((faults["is_nuisance"] == 0).sum()) if not faults.empty else 0,
        "nuisance_alarms": int((faults["is_nuisance"] == 1).sum()) if not faults.empty else 0,
        "failures": int(telemetry["failure"].sum()),
        "failure_rate": float(telemetry["failure"].mean()) if len(telemetry) else 0.0,
        "db_path": str(db_path),
    }


# =====================================================================
# Query helpers -- the only route to the data
# =====================================================================

def get_meta(db_path: Path | str = DEFAULT_DB) -> dict[str, str]:
    rows = query("SELECT key, value FROM meta_ingest", db_path=db_path)
    return dict(zip(rows["key"], rows["value"]))


def get_lines(db_path: Path | str = DEFAULT_DB) -> pd.DataFrame:
    """Units in the estate. Named `get_lines` for backward compatibility."""
    return query("SELECT * FROM dim_unit ORDER BY func_loc", db_path=db_path)


def get_telemetry(
    func_loc: str | None = None, limit: int | None = None, db_path: Path | str = DEFAULT_DB
) -> pd.DataFrame:
    sql = "SELECT * FROM fact_telemetry"
    params: tuple = ()
    if func_loc:
        sql += " WHERE func_loc = ?"
        params = (func_loc,)
    sql += " ORDER BY func_loc, ts"
    if limit:
        sql += f" LIMIT {int(limit)}"
    return query(sql, params, db_path=db_path)


def get_fault_events(
    func_loc: str | None = None,
    include_nuisance: bool = True,
    db_path: Path | str = DEFAULT_DB,
) -> pd.DataFrame:
    sql = "SELECT * FROM fact_fault_event WHERE 1=1"
    params: list = []
    if func_loc:
        sql += " AND func_loc = ?"
        params.append(func_loc)
    if not include_nuisance:
        sql += " AND is_nuisance = 0"
    sql += " ORDER BY ts"
    return query(sql, tuple(params), db_path=db_path)


def table_counts(db_path: Path | str = DEFAULT_DB) -> dict[str, int]:
    return {
        t: int(query(f"SELECT COUNT(*) AS n FROM {t}", db_path=db_path)["n"].iloc[0])
        for t in ("dim_unit", "fact_telemetry", "fact_fault_event")
    }


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(PROJECT_ROOT))
    result = build_database()
    print("=" * 62)
    print("DATABASE BUILD")
    print("=" * 62)
    for key, value in result.items():
        print(f"  {key:<20} {value:.2%}" if key == "failure_rate" else f"  {key:<20} {value}")
    print("\n  tables:", table_counts(result["db_path"]))
