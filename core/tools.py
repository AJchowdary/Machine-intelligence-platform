"""Tool layer -- the single source of truth.

Every number the dashboard shows and every number the copilot says comes from
these functions. That is the whole design: a chart and the chat cannot
disagree, because they are reading the same value.

The classic way an LLM demo falls apart live is the model confidently stating a
figure that contradicts the chart next to it. The fix is not a better prompt --
it is not letting the model produce numbers at all. It calls a function, gets
JSON, and describes what came back.

Every tool returns plain JSON-serialisable data, so it can be handed to a
language model, rendered in a table, or asserted against in a test.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from core.orchestrator import AnalysisResult


def _clean(value: Any) -> Any:
    """Make numpy/pandas types JSON-safe."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if np.isnan(value) or np.isinf(value) else float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if pd.isna(value) if np.isscalar(value) else False:
        return None
    return value


def _records(df: pd.DataFrame, columns: list[str], limit: int | None = None) -> list[dict]:
    cols = [c for c in columns if c in df.columns]
    out = df[cols]
    if limit:
        out = out.head(limit)
    return [_clean(r) for r in out.to_dict(orient="records")]


class PlantTools:
    """Fixed, parameterised access to the analysis.

    Deliberately NOT free-form SQL or arbitrary code execution. A language
    model generating queries against plant data is a correctness and security
    problem you would have to defend; a fixed tool surface is neither.
    """

    def __init__(self, result: AnalysisResult, profile):
        self.result = result
        self.profile = profile

    # -- fleet ----------------------------------------------------------

    def get_fleet_kpis(self) -> dict:
        """Overall fleet health: line count, availability, alert burden, failure rate."""
        f = self.result.diagnostics.fleet
        return _clean(
            {
                "lines": f.lines,
                "plants": f.plants,
                "observations": f.observations,
                "period_hours": round(f.span_hours),
                "period_days": round(f.span_hours / 24, 1),
                "failure_observations": f.failures,
                "failure_rate_pct": round(f.failure_rate * 100, 2),
                "availability_pct": round(f.availability * 100, 1),
                "availability_note": "Proxy -- excludes planned production time.",
                "total_downtime_hours": round(f.total_downtime_min / 60),
                "alerts_total": f.fault_events,
                "alerts_per_week": round(f.alerts_per_week),
                "actionable_alert_pct": round(f.actionable_share * 100, 1),
                "nuisance_alarms": f.nuisance_alarms,
            }
        )

    def get_top_risks(self, n: int = 5) -> dict:
        """The n highest-risk lines, ranked, with predicted mode and component."""
        by_line = self.result.prediction.by_line.head(int(n))
        rows = []
        for _, r in by_line.iterrows():
            rc = self.result.causes.get(r["func_loc"])
            rows.append(
                {
                    "func_loc": r["func_loc"],
                    "plant": r.get("plant_name"),
                    "failure_probability_pct": round(float(r["failure_probability"] or 0) * 100, 1),
                    "risk_tier": r.get("risk_label"),
                    "alerting": bool(r.get("alerting")),
                    "predicted_mode": rc.mode_name if rc else None,
                    "component": rc.component if rc else None,
                    "tool_wear_min": _clean(r.get("current_tool_wear")),
                }
            )
        return _clean(
            {
                "alerting_threshold": round(self.result.prediction.threshold, 3),
                "threshold_note": (
                    "Chosen to minimise expected cost, not set at 0.5. Missing a "
                    "failure costs far more than an unnecessary inspection."
                ),
                "lines": rows,
            }
        )

    def get_anomalies(self, n: int = 5) -> dict:
        """Units ranked by share of readings flagged unusual.

        Anomaly detection is unsupervised -- it needs no failure labels -- so
        this is often the only substantive answer available on a fresh dataset.
        The copilot had no way to reach it, which meant the one thing that
        always works was the one thing it could not talk about.
        """
        by_line = self.result.prediction.by_line if self.result.prediction else None
        if by_line is None or by_line.empty or "anomaly_share" not in by_line.columns:
            return {"units": [], "note": "No anomaly scores available."}

        cols = [c for c in ("func_loc", "anomaly_share", "max_anomaly_score",
                            "failure_probability") if c in by_line.columns]
        ranked = by_line.sort_values("anomaly_share", ascending=False).head(n)
        return {
            "units": _records(ranked, cols),
            "fleet_anomaly_share": _clean(by_line["anomaly_share"].mean()),
            "note": ("Anomalous means statistically unlike the rest of this "
                     "dataset. It does not mean faulty, and it is not a "
                     "prediction -- it needs no labels, which is why it works "
                     "when prediction cannot."),
        }

    def compare_plants(self) -> dict:
        """Failure rate and downtime for each plant."""
        return _clean(
            {
                "plants": _records(
                    self.result.diagnostics.by_plant,
                    ["plant_name", "lines", "failures", "failure_rate", "real_downtime_min"],
                )
            }
        )

    # -- one line -------------------------------------------------------

    def explain_line(self, func_loc: str) -> dict:
        """Why a specific line is at risk: drivers, physical check, confidence."""
        by_line = self.result.prediction.by_line
        match = by_line[by_line["func_loc"].str.upper().str.contains(func_loc.upper(), regex=False)]
        if match.empty:
            return {
                "error": f"No line matching '{func_loc}'.",
                "available_lines": list(by_line["func_loc"]),
            }

        row = match.iloc[0]
        rc = self.result.causes.get(row["func_loc"])
        if rc is None:
            return {"error": f"No explanation available for {row['func_loc']}."}

        return _clean(
            {
                "func_loc": rc.func_loc,
                "plant": row.get("plant_name"),
                "failure_probability_pct": round(rc.failure_probability * 100, 1),
                "risk_tier": row.get("risk_label"),
                "predicted_mode": rc.mode_name,
                "component": rc.component,
                "confidence": rc.confidence,
                "drivers": [
                    {
                        "sensor": d.label,
                        "value": round(d.value, 1),
                        "unit": d.unit,
                        "effect": d.direction,
                        "contribution": round(d.shap_value, 3),
                    }
                    for d in rc.drivers
                ],
                "physical_check": rc.evidence,
                "sap_damage_code": rc.sap_damage_code,
                "sap_cause_code": rc.sap_cause_code,
                "caveat": rc.caveat,
            }
        )

    def get_notification(self, func_loc: str) -> dict:
        """The draft SAP PM maintenance notification for a line, if one exists."""
        if self.result.planner is None:
            return {"error": "No planner output."}
        for n in self.result.planner.notifications:
            if func_loc.upper() in n.functional_location.upper():
                d = n.as_dict()
                d["long_text"] = n.long_text
                return _clean(d)
        return {
            "error": f"No notification raised for '{func_loc}' -- it is below the alerting threshold.",
            "notifications_raised": [
                n.functional_location for n in self.result.planner.notifications
            ],
        }

    # -- faults ---------------------------------------------------------

    def get_fault_pareto(self, n: int = 6) -> dict:
        """Fault codes ranked by downtime, not by how often they fire."""
        pareto = self.result.diagnostics.pareto
        if pareto.empty:
            return {"error": "No fault data."}
        rows = []
        for _, r in pareto.head(int(n)).iterrows():
            rows.append(
                {
                    "fault_code": r["fault_code"],
                    "events": int(r["events"]),
                    "downtime_hours": round(r["downtime_min"] / 60),
                    "share_of_downtime_pct": round(r["downtime_share"] * 100, 1),
                    "mttr_hours": round(r["mttr_hours"], 1),
                    "is_nuisance": bool(r["is_nuisance"]),
                    "component": r.get("component"),
                }
            )
        nuisance = pareto[pareto["is_nuisance"] == 1]
        return _clean(
            {
                "ranked_by": "total downtime minutes",
                "why": (
                    "Ranking by event count surfaces whichever nuisance alarm is "
                    "noisiest. Ranking by downtime surfaces what costs production."
                ),
                "codes": rows,
                "nuisance_share_of_events_pct": round(nuisance["event_share"].sum() * 100),
                "nuisance_share_of_downtime_pct": round(nuisance["downtime_share"].sum() * 100),
            }
        )

    def get_lead_times(self) -> dict:
        """Which alarm codes genuinely precede a line stop, and by how long."""
        lt = self.result.prediction.lead_times
        if lt.empty:
            return {"error": "No precursor analysis available."}
        sig = lt[lt["is_significant"]]
        return _clean(
            {
                "base_rate_pct": round(float(lt["base_rate"].iloc[0]) * 100, 1),
                "base_rate_note": (
                    "Share of random moments followed by a stop within 8 hours. "
                    "A code must beat this to count as a real precursor."
                ),
                "codes_tested": len(lt),
                "significant_count": len(sig),
                "significant": [
                    {
                        "code": r["precursor_code"],
                        "lift_vs_chance": round(r["lift"], 2),
                        "precision_pct": round(r["precision"] * 100),
                        "median_lead_minutes": round(r["median_lead_min"]),
                        "share_of_stops_covered_pct": round(r["recall"] * 100),
                        "occurrences": int(r["occurrences"]),
                    }
                    for _, r in sig.iterrows()
                ],
                "rejected": [
                    {"code": r["precursor_code"], "lift_vs_chance": round(r["lift"], 2)}
                    for _, r in lt[~lt["is_significant"]].iterrows()
                ],
            }
        )

    def get_chattering_codes(self) -> dict:
        """Codes that fire constantly and get ignored -- the alert-fatigue mechanism."""
        ch = self.result.diagnostics.chatter
        if ch.empty:
            return {"chattering_codes": [], "note": "No chattering detected."}
        return _clean(
            {
                "chattering_codes": [
                    {
                        "code": r["fault_code"],
                        "events": int(r["events"]),
                        "acknowledged_pct": round(r["ack_rate"] * 100),
                        "downtime_hours": round(r["downtime_min"] / 60, 1),
                    }
                    for _, r in ch.iterrows()
                ],
                "why_it_matters": (
                    "A technician who sees a code forty times a shift stops reading "
                    "it -- and then misses the one time it mattered."
                ),
            }
        )

    # -- decisions & model ----------------------------------------------

    def get_alert_budget(self, threshold: float | None = None) -> dict:
        """The precision / alert-volume tradeoff at a given threshold."""
        if self.result.planner is None or self.result.planner.budget_curve.empty:
            return {"error": "No alert budget curve."}
        curve = self.result.planner.budget_curve
        t = float(threshold if threshold is not None else self.result.prediction.threshold)
        row = curve.loc[(curve["threshold"] - t).abs().idxmin()]
        best = curve.loc[curve["expected_cost"].idxmin()]
        return _clean(
            {
                "threshold": round(float(row["threshold"]), 3),
                "alerts_per_week": round(float(row["alerts_per_week"])),
                "precision_pct": round(float(row["precision"]) * 100),
                "recall_pct": round(float(row["recall"]) * 100),
                "missed_failures": int(row["missed_failures"]),
                "false_alarms": int(row["false_alarms"]),
                "expected_cost_usd": round(float(row["expected_cost"])),
                "cost_optimal_threshold": round(float(best["threshold"]), 3),
            }
        )

    def get_model_performance(self) -> dict:
        """Model metrics -- deliberately excluding accuracy."""
        m = self.result.models.metrics
        return _clean(
            {
                "algorithm": self.result.models.algorithm,
                "precision": round(m.precision, 3),
                "recall": round(m.recall, 3),
                "roc_auc": round(m.roc_auc, 3),
                "pr_auc": round(m.pr_auc, 3),
                "operating_threshold": round(m.threshold, 3),
                "confusion": {
                    "true_positives": m.true_positives,
                    "false_positives": m.false_positives,
                    "true_negatives": m.true_negatives,
                    "false_negatives": m.false_negatives,
                },
                "failure_rate_pct": round(m.positive_rate * 100, 2),
                "why_no_accuracy": (
                    f"Failures are {m.positive_rate:.1%} of observations. A model "
                    f"predicting 'no failure' every time would score "
                    f"{m.baseline_accuracy:.1%} accuracy and catch nothing. "
                    f"Recall and PR-AUC are the honest measures here."
                ),
            }
        )

    def get_data_quality(self) -> dict:
        """The validation report produced before anything was scored."""
        q = self.result.quality
        return _clean(
            {
                "verdict": q.verdict.value,
                "can_proceed": q.can_proceed,
                "rows": q.rows,
                "checks": [
                    {"check": c.name, "result": c.verdict.value, "detail": c.detail}
                    for c in q.checks
                ],
            }
        )

    def get_data_provenance(self) -> dict:
        """Where the data came from and what about it is a translation."""
        return {
            "dataset": self.profile.source.get("dataset"),
            "url": self.profile.source.get("url"),
            "disclosure": self.profile.disclosure,
            "real": "Sensor values and failure labels.",
            "translated": "Extrusion framing, plant hierarchy, fault codes, SAP mapping.",
        }


# =====================================================================
# Schemas -- what the language model is allowed to call
# =====================================================================

TOOL_SCHEMAS: list[dict] = [
    {
        "name": "get_fleet_kpis",
        "description": "Overall fleet health: line count, availability, failure rate, alert burden. Use for general 'how are we doing' questions.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_top_risks",
        "description": "The highest-risk lines, ranked, with predicted failure mode and implicated component. Use for 'which machine needs attention' questions.",
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer", "description": "How many lines to return (default 5)."}},
        },
    },
    {
        "name": "explain_line",
        "description": "Why one specific line is at risk: sensor drivers, physical check, confidence, SAP codes. Use for 'why is X at risk' questions.",
        "parameters": {
            "type": "object",
            "properties": {"func_loc": {"type": "string", "description": "Line identifier, e.g. 'L04' or 'NVLX-PLT03-EXT-L04'."}},
            "required": ["func_loc"],
        },
    },
    {
        "name": "get_notification",
        "description": "The draft SAP PM maintenance notification for a line: priority, damage code, required-by date, costs.",
        "parameters": {
            "type": "object",
            "properties": {"func_loc": {"type": "string"}},
            "required": ["func_loc"],
        },
    },
    {
        "name": "get_fault_pareto",
        "description": "Fault codes ranked by total downtime. Use for 'which faults cost us most' questions.",
        "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}},
    },
    {
        "name": "get_lead_times",
        "description": "Which alarm codes genuinely precede a line stop and by how many minutes. Use for 'how much warning do we get' questions.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_chattering_codes",
        "description": "Alarm codes that fire constantly and are ignored by operators.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "compare_plants",
        "description": "Failure rate and downtime per plant. Use for comparing sites.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_alert_budget",
        "description": "Alert volume, precision and missed failures at a given decision threshold.",
        "parameters": {
            "type": "object",
            "properties": {"threshold": {"type": "number", "description": "Optional; defaults to the operating threshold."}},
        },
    },
    {
        "name": "get_model_performance",
        "description": "Model metrics: precision, recall, ROC-AUC, PR-AUC, confusion matrix. Use for 'how accurate is it' questions.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_anomalies",
        "description": (
            "Units ranked by share of readings flagged statistically unusual. "
            "Unsupervised -- works without failure labels, so this is often the "
            "only substantive answer on an unlabelled dataset."
        ),
        "parameters": {
            "type": "object",
            "properties": {"n": {"type": "integer", "description": "How many units to return."}},
        },
    },
    {
        "name": "get_data_quality",
        "description": "The data validation report produced before scoring.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "get_data_provenance",
        "description": "Where the data came from and which parts are an analytical translation.",
        "parameters": {"type": "object", "properties": {}},
    },
]


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_fault_events, get_lines, get_telemetry
    from core.orchestrator import Orchestrator
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    res = Orchestrator(prof).run(
        get_telemetry(db_path=db), get_fault_events(db_path=db), get_lines(db_path=db)
    )
    tools = PlantTools(res, prof)

    print("=" * 70)
    print("TOOL LAYER -- every tool exercised")
    print("=" * 70)
    checks = [
        ("get_fleet_kpis", lambda: tools.get_fleet_kpis()),
        ("get_top_risks(3)", lambda: tools.get_top_risks(3)),
        ("explain_line('L04')", lambda: tools.explain_line("L04")),
        ("get_notification('L04')", lambda: tools.get_notification("L04")),
        ("get_fault_pareto(4)", lambda: tools.get_fault_pareto(4)),
        ("get_lead_times", lambda: tools.get_lead_times()),
        ("get_chattering_codes", lambda: tools.get_chattering_codes()),
        ("compare_plants", lambda: tools.compare_plants()),
        ("get_alert_budget", lambda: tools.get_alert_budget()),
        ("get_model_performance", lambda: tools.get_model_performance()),
        ("get_anomalies", lambda: tools.get_anomalies()),
        ("get_data_quality", lambda: tools.get_data_quality()),
        ("get_data_provenance", lambda: tools.get_data_provenance()),
        ("explain_line('NOPE')", lambda: tools.explain_line("NOPE")),  # must fail gracefully
    ]
    ok = fail = 0
    for name, fn in checks:
        try:
            out = fn()
            json.dumps(out)  # must be serialisable for the LLM
            print(f"  OK   {name:<26} {len(json.dumps(out)):>6,} bytes")
            ok += 1
        except Exception as exc:
            print(f"  FAIL {name:<26} {type(exc).__name__}: {exc}")
            fail += 1
    print(f"\n  {ok} passed, {fail} failed\n")

    print("SAMPLE -- get_top_risks(2):")
    print(json.dumps(tools.get_top_risks(2), indent=2)[:900])
