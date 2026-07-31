"""Machine profile loader.

The profile YAML holds every piece of asset-specific knowledge in the system.
Nothing downstream hard-codes a sensor name, a failure mode, a threshold or a
SAP code -- it all comes from here.

Onboarding a new asset class means writing a new YAML file, not touching code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from pathlib import Path
from typing import Any

import yaml

PROFILE_DIR = Path(__file__).resolve().parent.parent / "machine_profiles"
DEFAULT_PROFILE = "extrusion_line"


class ProfileError(ValueError):
    """Raised when a profile is missing or structurally invalid."""


@dataclass(frozen=True)
class Tag:
    """One sensor channel."""

    source: str
    name: str
    label: str
    unit: str | None
    valid_range: tuple[float, float] | None = None
    categorical: bool = False
    values: list[str] = field(default_factory=list)
    plc_tag_example: str | None = None
    primary_health_signal: bool = False


@dataclass(frozen=True)
class FailureMode:
    """One failure mode, with everything needed to act on it."""

    id: str
    source_column: str
    name: str
    extrusion_name: str
    component: str
    fault_code: str
    severity: str
    action: str
    typical_repair_hours: float
    sap: dict[str, str]
    physical_rule: str | None = None


@dataclass(frozen=True)
class RiskTier:
    id: str
    label: str
    min_probability: float
    color: str
    urgency_hours: int | None


class MachineProfile:
    """Parsed, validated machine profile.

    Attribute access is deliberately explicit rather than dict-diving, so a
    malformed profile fails loudly at load time instead of silently producing
    wrong numbers three layers downstream.
    """

    def __init__(self, raw: dict[str, Any], path: Path):
        self._raw = raw
        self.path = path
        self._validate(raw, path)

        meta = raw["profile"]
        self.id: str = meta["id"]
        self.name: str = meta["name"]
        self.version: str = str(meta.get("version", "0"))
        self.description: str = meta.get("description", "").strip()

        self.source: dict[str, Any] = raw.get("source", {})
        self.disclosure: str = self.source.get("disclosure", "").strip()

        self.tags: list[Tag] = [
            Tag(
                source=t["source"],
                name=t["name"],
                label=t["label"],
                unit=t.get("unit"),
                valid_range=tuple(t["valid_range"]) if t.get("valid_range") else None,
                categorical=bool(t.get("categorical", False)),
                values=t.get("values", []) or [],
                plc_tag_example=t.get("plc_tag_example"),
                primary_health_signal=bool(t.get("primary_health_signal", False)),
            )
            for t in raw["tags"]
        ]

        self.derived_features: list[dict[str, Any]] = raw.get("derived_features", [])

        self.failure_modes: list[FailureMode] = [
            FailureMode(
                id=m["id"],
                source_column=m["source_column"],
                name=m["name"],
                extrusion_name=m["extrusion_name"],
                component=m["component"],
                fault_code=m["fault_code"],
                severity=m["severity"],
                action=m["action"],
                typical_repair_hours=float(m["typical_repair_hours"]),
                sap=dict(m["sap"]),
                physical_rule=m.get("physical_rule"),
            )
            for m in raw["failure_modes"]
        ]

        self.grade_strain_limit: dict[str, int] = raw.get("grade_strain_limit", {})
        self.nuisance_alarms: list[dict[str, Any]] = raw.get("nuisance_alarms", [])
        self.precursors: list[dict[str, Any]] = raw.get("precursors", [])
        self.tool_life_nominal_min: float = float(raw.get("tool_life_nominal_min", 220))
        self.hierarchy: dict[str, Any] = raw["hierarchy"]
        self.cost_model: dict[str, Any] = raw.get("cost_model", {})

        self.risk_tiers: list[RiskTier] = sorted(
            (
                RiskTier(
                    id=t["id"],
                    label=t["label"],
                    min_probability=float(t["min_probability"]),
                    color=t["color"],
                    urgency_hours=t.get("urgency_hours"),
                )
                for t in raw.get("risk_tiers", [])
            ),
            key=lambda t: t.min_probability,
            reverse=True,
        )

    # -- validation ------------------------------------------------------

    @staticmethod
    def _validate(raw: dict[str, Any], path: Path) -> None:
        required = ["profile", "tags", "failure_modes", "hierarchy"]
        missing = [k for k in required if k not in raw]
        if missing:
            raise ProfileError(f"{path.name}: missing required section(s): {', '.join(missing)}")

        names = [t.get("name") for t in raw["tags"]]
        if len(names) != len(set(names)):
            raise ProfileError(f"{path.name}: duplicate tag names")

        for mode in raw["failure_modes"]:
            if "sap" not in mode:
                raise ProfileError(f"{path.name}: failure mode {mode.get('id')} has no SAP mapping")

    # -- lookups ---------------------------------------------------------

    @property
    def numeric_tags(self) -> list[Tag]:
        return [t for t in self.tags if not t.categorical]

    @property
    def sensor_columns(self) -> list[str]:
        """Semantic names of the numeric sensor channels."""
        return [t.name for t in self.numeric_tags]

    @property
    def feature_columns(self) -> list[str]:
        """Everything the model trains on: raw sensors plus derived features."""
        return self.sensor_columns + [f["name"] for f in self.derived_features]

    @property
    def column_map(self) -> dict[str, str]:
        """Source column name -> semantic name."""
        return {t.source: t.name for t in self.tags}

    @property
    def primary_signal(self) -> Tag | None:
        return next((t for t in self.tags if t.primary_health_signal), None)

    def tag(self, name: str) -> Tag:
        for t in self.tags:
            if t.name == name:
                return t
        raise KeyError(f"no tag named {name!r} in profile {self.id}")

    def label_for(self, name: str) -> str:
        """Human label for a sensor or derived feature; falls back to the raw name."""
        for t in self.tags:
            if t.name == name:
                return t.label
        for f in self.derived_features:
            if f["name"] == name:
                return f.get("label", name)
        return name

    def unit_for(self, name: str) -> str | None:
        for t in self.tags:
            if t.name == name:
                return t.unit
        for f in self.derived_features:
            if f["name"] == name:
                return f.get("unit")
        return None

    def failure_mode(self, mode_id: str) -> FailureMode:
        for m in self.failure_modes:
            if m.id == mode_id:
                return m
        raise KeyError(f"no failure mode {mode_id!r} in profile {self.id}")

    def mode_by_fault_code(self, code: str) -> FailureMode | None:
        return next((m for m in self.failure_modes if m.fault_code == code), None)

    @property
    def mode_ids(self) -> list[str]:
        return [m.id for m in self.failure_modes]

    def risk_tier(self, probability: float) -> RiskTier:
        """Map a failure probability onto its tier. Tiers are sorted descending."""
        for tier in self.risk_tiers:
            if probability >= tier.min_probability:
                return tier
        return self.risk_tiers[-1]

    # -- hierarchy -------------------------------------------------------

    def functional_locations(self) -> list[dict[str, str]]:
        """Every unit in the estate as an SAP-style functional location.

            NVLX > NVLX-PLT01 > NVLX-PLT01-EXT > NVLX-PLT01-EXT-L03

        Two layouts are supported. A hand-written profile declares plants and a
        line count. A generated profile supplies an explicit unit list, taken
        from a real asset-id column where the data had one.
        """
        enterprise = self.hierarchy["enterprise"]
        area = self.hierarchy["area_code"]
        out: list[dict[str, str]] = []

        units = self.hierarchy.get("units")
        if units:
            plant = self.hierarchy.get("plants", [{"id": "SITE01", "name": "Site"}])[0]
            for raw in units:
                # Keep the source identifier readable but SQL-safe.
                token = re.sub(r"[^A-Za-z0-9]+", "", str(raw))[:12].upper() or "UNIT"
                out.append(
                    {
                        "func_loc": f"{enterprise}-{plant['id']}-{area}-{token}",
                        "plant_id": plant["id"],
                        "plant_name": plant.get("name", "Site"),
                        "area": area,
                        "line_name": token,
                        "equipment_id": f"EQ-{token}",
                    }
                )
            return out

        for plant in self.hierarchy["plants"]:
            for i in range(1, int(plant["lines"]) + 1):
                line = f"L{i:02d}"
                out.append(
                    {
                        "func_loc": f"{enterprise}-{plant['id']}-{area}-{line}",
                        "plant_id": plant["id"],
                        "plant_name": plant["name"],
                        "area": area,
                        "line_name": line,
                        "equipment_id": f"EQ-{plant['id']}-{area}-{line}",
                    }
                )
        return out

    @property
    def line_count(self) -> int:
        units = self.hierarchy.get("units")
        if units:
            return len(units)
        return sum(int(p["lines"]) for p in self.hierarchy["plants"])

    @property
    def generated(self) -> bool:
        """True when this profile was inferred rather than hand-written."""
        return self.id == "generated"

    @property
    def interpretation_source(self) -> str:
        return self.source.get("interpretation_source", "hand-written profile")

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"<MachineProfile {self.id} v{self.version}: "
            f"{len(self.tags)} tags, {len(self.failure_modes)} modes, "
            f"{self.line_count} lines>"
        )


def profile_from_dict(raw: dict[str, Any], name: str = "generated") -> MachineProfile:
    """Build a profile from an in-memory dict, as emitted by the Profiler Agent."""
    return MachineProfile(raw, Path(f"<{name}>"))


def load_profile(name: str = DEFAULT_PROFILE, profile_dir: Path | None = None) -> MachineProfile:
    """Load and validate a machine profile by name."""
    directory = profile_dir or PROFILE_DIR
    path = directory / f"{name}.yaml"
    if not path.exists():
        available = sorted(p.stem for p in directory.glob("*.yaml"))
        raise ProfileError(
            f"no profile {name!r} in {directory}. Available: {', '.join(available) or 'none'}"
        )
    with path.open() as fh:
        raw = yaml.safe_load(fh)
    return MachineProfile(raw, path)


def available_profiles(profile_dir: Path | None = None) -> list[str]:
    directory = profile_dir or PROFILE_DIR
    return sorted(p.stem for p in directory.glob("*.yaml"))


if __name__ == "__main__":
    p = load_profile()
    print(p)
    print(f"\nProfile:   {p.name} v{p.version}")
    print(f"Sensors:   {', '.join(p.sensor_columns)}")
    print(f"Derived:   {', '.join(f['name'] for f in p.derived_features)}")
    print(f"Modes:     {', '.join(f'{m.id}({m.fault_code})' for m in p.failure_modes)}")
    print(f"Nuisance:  {len(p.nuisance_alarms)} codes")
    print(f"Lines:     {p.line_count}")
    for loc in p.functional_locations()[:3]:
        print(f"           {loc['func_loc']}  ->  {loc['equipment_id']}")
    print("           ...")
    print(f"Tiers:     {', '.join(f'{t.label}>={t.min_probability}' for t in p.risk_tiers)}")
    primary = p.primary_signal
    print(f"Primary:   {primary.label if primary else 'none'}")
