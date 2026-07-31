"""Profiler Agent.

Turns an arbitrary machine dataset into a machine profile the rest of the
pipeline can run on. This is what makes the system machine-agnostic.

Two stages, and the split matters:

  STRUCTURE (always, deterministic)
      core.schema works out what each column IS -- sensor, label, entity,
      timestamp, identifier -- from the data alone. No LLM, no assumptions.
      This is what the analytics actually need, and it is never guessed.

  MEANING (optional, LLM)
      A language model reads the column names and value ranges and infers what
      the machine IS and what its columns MEASURE. 'Oil_temperature' ranging
      49-79 is probably degrees Celsius on a compressor; 'TP2' at 0.9-2.4 is
      probably a pressure in bar.

Everything from the second stage is marked INFERRED. The system does not know
what machine it is looking at -- it has read some column names and formed a
plausible view. Presenting that as knowledge would be the overclaim this
project avoids everywhere else.

Without an LLM the pipeline still runs: generic column labels, no domain
interpretation, and a single unclassified failure mode. All the maths is
identical.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from core.schema import DatasetProfile, Role, profile_dataset
from llm.provider import LLMProvider, get_provider

# Cap how much of the digest goes to the model -- a 500-column file would
# otherwise blow the context and cost.
MAX_COLUMNS_TO_DESCRIBE = 60

SYSTEM_PROMPT = """You are an industrial reliability engineer examining an
unfamiliar machine dataset.

You are given column names with their measured ranges. Infer what the machine is
and what each column measures.

RULES:
1. You are INFERRING from column names and value ranges. Say so. Never state a
   guess as fact.
2. If a column name is opaque ('TP2', 'sensor_04'), say so and give your best
   guess with low confidence. Do not invent a confident meaning.
3. Failure modes must be plausible for the machine you think this is, and each
   must reference sensors that actually exist in the data.
4. Derived features must be valid pandas expressions using ONLY the exact
   `slug` names given. Propose them only where the physics is genuinely
   meaningful (a temperature differential, a power term). Return an empty list
   rather than inventing arithmetic.
5. Units: infer from magnitude where you reasonably can. Kelvin vs Celsius is
   usually obvious from the range. Say null when unsure.

Return ONLY valid JSON matching this schema:

{
  "machine_type": "short name, e.g. 'Air compressor' or 'Unknown rotating equipment'",
  "confidence": "high | medium | low",
  "description": "2-3 sentences on what this machine does and how it fails",
  "columns": [
    {"slug": "<exact slug given>", "meaning": "what it measures",
     "unit": "K|C|bar|rpm|Nm|A|V|mm/s|null", "confidence": "high|medium|low"}
  ],
  "derived_features": [
    {"name": "snake_case_name", "label": "Human Label", "unit": "...",
     "expr": "pandas expression using slugs only", "meaning": "why it matters"}
  ],
  "failure_modes": [
    {"id": "SHORT_ID", "name": "Human name", "component": "physical part",
     "fault_code": "UPPER-DASH-CODE", "severity": "critical|high|medium|low",
     "action": "what a technician should do",
     "typical_repair_hours": 4,
     "indicators": "which sensors would signal this"}
  ]
}"""


@dataclass
class InferredMeaning:
    """What the LLM believes about this dataset. All of it is a hypothesis."""

    machine_type: str = "Unknown machine"
    confidence: str = "none"
    description: str = ""
    column_meanings: dict[str, dict] = field(default_factory=dict)
    derived_features: list[dict] = field(default_factory=list)
    failure_modes: list[dict] = field(default_factory=list)
    source: str = "statistical only — no language model configured"
    raw_response: str = ""


@dataclass
class ProfilerResult:
    dataset: DatasetProfile
    meaning: InferredMeaning
    profile_dict: dict[str, Any]
    warnings: list[str] = field(default_factory=list)

    @property
    def machine_type(self) -> str:
        return self.meaning.machine_type

    @property
    def inferred(self) -> bool:
        return self.meaning.confidence != "none"

    def summary(self) -> str:
        return f"{self.machine_type} · {self.dataset.summary()}"


class ProfilerAgent:
    """Builds a machine profile for a dataset it has never seen."""

    name = "Profiler"

    def __init__(self, provider: LLMProvider | None = None):
        self.provider = provider or get_provider()

    def run(self, df: pd.DataFrame, filename: str = "uploaded data") -> ProfilerResult:
        dataset = profile_dataset(df)
        warnings: list[str] = []

        if not dataset.analysable:
            warnings.append(
                f"Only {len(dataset.sensors)} usable numeric channel(s) found. "
                f"At least 2 are needed for meaningful analysis."
            )

        meaning = self._infer_meaning(dataset) if self.provider.available else InferredMeaning()
        if not self.provider.available:
            warnings.append(
                "No language model configured — running with generic column labels "
                "and no domain interpretation. All numerical analysis is unaffected."
            )

        profile_dict, more = build_profile_dict(dataset, meaning, df, filename)
        warnings.extend(more)
        return ProfilerResult(dataset, meaning, profile_dict, warnings)

    # -- LLM ------------------------------------------------------------

    def _infer_meaning(self, dataset: DatasetProfile) -> InferredMeaning:
        digest = self._build_digest(dataset)
        try:
            resp = self.provider.complete(
                SYSTEM_PROMPT,
                [{"role": "user", "content": digest}],
                tools=None,
            )
            payload = _extract_json(resp.text)
            if payload is None:
                return InferredMeaning(source="language model returned unparseable JSON")

            return InferredMeaning(
                machine_type=str(payload.get("machine_type", "Unknown machine")),
                confidence=str(payload.get("confidence", "low")),
                description=str(payload.get("description", "")),
                column_meanings={
                    c["slug"]: c for c in payload.get("columns", []) if "slug" in c
                },
                derived_features=payload.get("derived_features", []) or [],
                failure_modes=payload.get("failure_modes", []) or [],
                source=f"inferred by {self.provider.name}",
                raw_response=resp.text[:4000],
            )
        except Exception as exc:  # noqa: BLE001
            return InferredMeaning(source=f"language model unavailable ({type(exc).__name__})")

    @staticmethod
    def _build_digest(dataset: DatasetProfile) -> str:
        lines = [
            f"Dataset: {dataset.n_rows:,} rows.",
            "",
            "Columns (slug — use these exact names in expressions):",
        ]
        shown = 0
        for c in dataset.columns:
            if c.role in (Role.IDENTIFIER, Role.CONSTANT, Role.IGNORED):
                continue
            if shown >= MAX_COLUMNS_TO_DESCRIBE:
                lines.append(f"  ... and {len(dataset.sensors) - shown} more sensors")
                break
            lines.append(f"  slug={c.slug!r}  original={c.name!r}  role={c.role.value}  {c.describe()}")
            shown += 1

        lines += [
            "",
            f"Time axis: {dataset.timestamp.name if dataset.timestamp else 'none'}",
            f"Asset/entity id: {dataset.entity.name if dataset.entity else 'none'}",
            f"Outcome label: {dataset.label.name if dataset.label else 'none — unlabelled data'}",
            "",
            "Infer what machine this is and what each column measures. Return JSON only.",
        ]
        return "\n".join(lines)


# =====================================================================
# Profile construction
# =====================================================================

def build_profile_dict(
    dataset: DatasetProfile,
    meaning: InferredMeaning,
    df: pd.DataFrame,
    filename: str = "uploaded data",
) -> tuple[dict[str, Any], list[str]]:
    """Assemble a profile in the same shape as the hand-written YAML.

    Emitting the identical structure is what lets the entire existing pipeline
    run against an inferred profile without modification.
    """
    warnings: list[str] = []
    machine = meaning.machine_type or "Unknown machine"

    # --- tags ---------------------------------------------------------
    tags = []
    for col in dataset.sensors:
        info = meaning.column_meanings.get(col.slug, {})
        rng = col.suggested_range
        tags.append({
            "source": col.name,
            "name": col.slug,
            "label": info.get("meaning") or col.label,
            "unit": info.get("unit") if info.get("unit") not in ("null", "") else None,
            "valid_range": list(rng) if rng else None,
            "inferred": bool(info),
            "inference_confidence": info.get("confidence", "none"),
        })

    for col in dataset.categoricals:
        values = [str(v) for v in df[col.name].dropna().unique()[:20]]
        tags.append({
            "source": col.name,
            "name": col.slug,
            "label": col.label,
            "unit": None,
            "categorical": True,
            "values": values,
        })

    # The single most-variable sensor stands in for a "primary health signal"
    # when nothing better is known.
    if tags:
        numeric = [t for t in tags if not t.get("categorical")]
        if numeric:
            spreads = {
                t["name"]: (df[t["source"]].std() / abs(df[t["source"]].mean()))
                if df[t["source"]].mean() else 0
                for t in numeric
            }
            primary = max(spreads, key=spreads.get)
            for t in numeric:
                if t["name"] == primary:
                    t["primary_health_signal"] = True

    # --- derived features, validated against the data -------------------
    derived = []
    for f in meaning.derived_features:
        expr = str(f.get("expr", ""))
        name = str(f.get("name", "")).strip()
        if not expr or not name:
            continue
        try:
            probe = df.rename(columns={c.name: c.slug for c in dataset.columns}).head(200)
            result = probe.eval(expr)
            if not np.isfinite(pd.to_numeric(result, errors="coerce")).any():
                raise ValueError("expression produced no finite values")
            derived.append({
                "name": name,
                "label": f.get("label", name),
                "unit": f.get("unit"),
                "expr": expr,
                "meaning": f.get("meaning", ""),
                "inferred": True,
            })
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"Discarded proposed feature {name!r}: {type(exc).__name__}")

    # --- failure modes --------------------------------------------------
    modes = []
    for m in meaning.failure_modes:
        mode_id = re.sub(r"[^A-Z0-9]", "", str(m.get("id", "")).upper())[:8] or f"MODE{len(modes)+1}"
        modes.append({
            "id": mode_id,
            "source_column": mode_id,
            "name": m.get("name", mode_id),
            "extrusion_name": m.get("name", mode_id),   # generic display name
            "component": m.get("component", "Unknown component"),
            "fault_code": m.get("fault_code", f"{mode_id}-FAULT"),
            "severity": m.get("severity", "medium"),
            "action": m.get("action", "Inspect the implicated component."),
            "typical_repair_hours": float(m.get("typical_repair_hours", 4) or 4),
            "indicators": m.get("indicators", ""),
            "inferred": True,
            "sap": {
                "damage_code": "UNKNOWN",
                "cause_code": "UNKNOWN",
                "notification_type": "M2",
                "planner_group": "GEN",
            },
        })

    if not modes:
        modes = [{
            "id": "UNCL",
            "source_column": "UNCL",
            "name": "Unclassified failure",
            "extrusion_name": "Unclassified failure",
            "component": "Undetermined",
            "fault_code": "UNCLASSIFIED-FAILURE",
            "severity": "high",
            "action": "Investigate using the contributing sensor readings below.",
            "typical_repair_hours": 4.0,
            "indicators": "",
            "inferred": False,
            "sap": {
                "damage_code": "UNKNOWN", "cause_code": "UNKNOWN",
                "notification_type": "M2", "planner_group": "GEN",
            },
        }]
        if meaning.confidence != "none":
            warnings.append(
                "No usable failure modes were inferred — using a single "
                "unclassified mode."
            )

    # --- hierarchy ------------------------------------------------------
    entity = dataset.entity
    if entity is not None:
        units = [str(v) for v in df[entity.name].dropna().unique()]
        hierarchy = {
            "enterprise": "PLANT",
            "area_code": "AREA",
            "area_name": "Assets",
            "from_column": entity.name,
            "units": units[:200],
            "plants": [{"id": "SITE01", "name": "Site", "lines": min(len(units), 200)}],
        }
    else:
        # No asset column. Partition into a modest number of synthetic units so
        # fleet comparison still means something -- and disclose it.
        n_units = 8 if dataset.n_rows >= 800 else max(2, dataset.n_rows // 100)
        hierarchy = {
            "enterprise": "PLANT",
            "area_code": "AREA",
            "area_name": "Assets",
            "from_column": None,
            "units": [f"UNIT-{i:02d}" for i in range(1, n_units + 1)],
            "plants": [{"id": "SITE01", "name": "Site", "lines": n_units}],
        }
        warnings.append(
            f"No asset/machine identifier column found — observations were split "
            f"into {n_units} synthetic units so fleet views work. This is a "
            f"presentation device, not real machine identity."
        )

    disclosure = (
        f"Structure (column roles, ranges, types) was determined from the data itself. "
        f"Machine type, column meanings and failure modes are "
        f"{'INFERRED by a language model from column names and value ranges' if meaning.confidence != 'none' else 'NOT interpreted — no language model was configured'}. "
        f"Treat all interpretation as a hypothesis to review, not as fact."
    )

    return {
        "profile": {
            "id": "generated",
            "name": machine,
            "version": "auto",
            "description": meaning.description or "Automatically profiled dataset.",
        },
        "source": {
            "dataset": filename,
            "rows_expected": dataset.n_rows,
            "disclosure": disclosure,
            "interpretation_source": meaning.source,
            "interpretation_confidence": meaning.confidence,
        },
        "tags": tags,
        "derived_features": derived,
        "failure_modes": modes,
        "hierarchy": hierarchy,
        "tool_life_nominal_min": 0,
        "grade_strain_limit": {},
        "nuisance_alarms": [],
        "precursors": [],
        "cost_model": {
            "planned_service_usd": 500,
            "unplanned_failure_usd": 12000,
            "downtime_rate_usd_per_hour": 3000,
            "mean_repair_hours": 4,
            "planned_downtime_factor": 0.15,
            "currency": "USD",
            "note": "Generic defaults — replace with site figures in the sidebar.",
        },
        "risk_tiers": [
            {"id": "critical", "min_probability": 0.60, "label": "Critical",
             "color": "#d62728", "urgency_hours": 8},
            {"id": "warning", "min_probability": 0.25, "label": "Warning",
             "color": "#ff7f0e", "urgency_hours": 72},
            {"id": "healthy", "min_probability": 0.0, "label": "Healthy",
             "color": "#2ca02c", "urgency_hours": None},
        ],
    }, warnings


def _extract_json(text: str) -> dict | None:
    """Pull a JSON object out of a model response that may be wrapped in prose."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    start, depth = text.find("{"), 0
    if start < 0:
        return None
    for i in range(start, len(text)):
        depth += (text[i] == "{") - (text[i] == "}")
        if depth == 0:
            try:
                return json.loads(text[start : i + 1])
            except json.JSONDecodeError:
                return None
    return None


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

    rng = np.random.default_rng(0)
    n = 900
    cases = {
        "MetroPT air compressor": pd.DataFrame({
            "timestamp": pd.date_range("2026-01-01", periods=n, freq="s").astype(str),
            "TP2": rng.normal(1, 0.5, n), "TP3": rng.normal(9, 0.5, n),
            "Oil_temperature": rng.normal(65, 5, n),
            "Motor_current": rng.normal(4, 2, n),
            "COMP": (rng.random(n) < 0.1).astype(int),
        }),
        "Azure PdM": pd.DataFrame({
            "datetime": pd.date_range("2026-01-01", periods=n, freq="h").astype(str),
            "machineID": rng.integers(1, 20, n),
            "volt": rng.normal(170, 15, n), "rotate": rng.normal(450, 50, n),
            "pressure": rng.normal(100, 11, n), "vibration": rng.normal(40, 5, n),
        }),
    }

    agent = ProfilerAgent()
    print(f"Provider: {agent.provider.describe()}\n")
    for name, df in cases.items():
        res = agent.run(df, filename=name)
        print("=" * 80)
        print(f"{name}  ->  {res.summary()}")
        print("=" * 80)
        print(f"  machine type   : {res.machine_type}")
        print(f"  interpretation : {res.meaning.source}")
        print(f"  sensors        : {len([t for t in res.profile_dict['tags'] if not t.get('categorical')])}")
        print(f"  derived        : {len(res.profile_dict['derived_features'])}")
        print(f"  failure modes  : {[m['id'] for m in res.profile_dict['failure_modes']]}")
        print(f"  units          : {len(res.profile_dict['hierarchy']['units'])}")
        for w in res.warnings:
            print(f"  WARN  {w}")
        print()
