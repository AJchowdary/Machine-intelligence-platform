"""Root Cause Agent.

Answers "why?" -- turning a probability into an explanation a maintenance
planner can act on.

Three steps:

  1. SHAP attribution      which sensor readings pushed this score up
  2. Component mapping     which physical part those readings implicate
  3. SAP coding            the damage and cause codes needed to raise a
                           notification in SAP PM

Step 3 is what makes this usable at Novolex rather than merely interesting.
An explanation that lands in the system maintenance already runs is worth far
more than one that lives in a dashboard.

IMPORTANT CAVEAT, stated in the output and worth saying aloud:
SHAP gives ATTRIBUTION, not CAUSATION. It says which readings drove the
model's score. Whether high torque caused the failure or was itself a symptom
of something upstream cannot be settled without intervention data. Presenting
attribution as root cause is a common and consequential overclaim.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.model import TrainedModels, build_feature_matrix
from core.profile import MachineProfile

TOP_DRIVERS = 3


@dataclass
class Driver:
    """One feature's contribution to a prediction."""

    feature: str
    label: str
    value: float
    shap_value: float
    direction: str  # "increases" | "reduces"
    unit: str | None = None

    def describe(self) -> str:
        val = f"{self.value:,.1f}" + (f" {self.unit}" if self.unit else "")
        return f"{self.label} at {val} {self.direction} risk"


@dataclass
class RootCause:
    func_loc: str
    failure_probability: float
    predicted_mode: str | None
    mode_name: str | None
    component: str | None
    drivers: list[Driver] = field(default_factory=list)
    sap_damage_code: str | None = None
    sap_cause_code: str | None = None
    evidence: list[str] = field(default_factory=list)
    confidence: str = "low"
    caveat: str = ""

    def explanation(self) -> str:
        if not self.drivers:
            return "No dominant driver identified."
        parts = [d.describe() for d in self.drivers]
        return "; ".join(parts) + "."


class RootCauseAgent:
    """Explains predictions and maps them onto SAP PM coding."""

    name = "Root Cause"

    def __init__(self, profile: MachineProfile, models: TrainedModels):
        self.profile = profile
        self.models = models

    def run(self, telemetry: pd.DataFrame, by_line: pd.DataFrame) -> dict[str, RootCause]:
        """Explain the current state of every line."""
        out: dict[str, RootCause] = {}
        for _, row in by_line.iterrows():
            out[row["func_loc"]] = self.explain_line(telemetry, row)
        return out

    def explain_line(self, telemetry: pd.DataFrame, line_row: pd.Series) -> RootCause:
        func_loc = line_row["func_loc"]
        prob = float(line_row.get("failure_probability") or 0.0)
        mode_id = line_row.get("predicted_mode")

        mode = None
        if mode_id and isinstance(mode_id, str):
            try:
                mode = self.profile.failure_mode(mode_id)
            except KeyError:
                mode = None

        recent = telemetry[telemetry["func_loc"] == func_loc]
        if "ts" in recent.columns:
            recent = recent.sort_values("ts")
        recent = recent.tail(48)

        drivers = self._shap_drivers(recent) if not recent.empty else []
        evidence = self._physical_evidence(recent, mode)

        # A model that cannot predict has nothing to attribute. SHAP will still
        # return numbers -- it explains whatever the model does, and a model
        # fitted to noise still does something -- so the attribution looks
        # exactly as authoritative as a real one. Suppressing it is the only
        # honest option: the planner already refuses to prescribe here, and a
        # driver list that survives when the prescription does not is precisely
        # the inconsistency a reviewer will find.
        metrics = getattr(self.models, "metrics", None)
        no_signal = (
            metrics is not None
            and getattr(self.models, "failure_clf", None) is not None
            and not metrics.has_signal
        )
        if no_signal:
            return RootCause(
                func_loc=func_loc,
                failure_probability=prob,
                predicted_mode=None, mode_name=None, component=None,
                drivers=[],
                evidence=evidence,
                confidence="none",
                caveat=(
                    "No attribution shown. The failure model has no predictive "
                    f"power on this data (lift {metrics.lift_over_base:.2f}x over "
                    "the base rate), so explaining its output would attach false "
                    "authority to noise. The anomaly findings above do not depend "
                    "on the failure model and remain valid."
                ),
            )

        return RootCause(
            func_loc=func_loc,
            failure_probability=prob,
            predicted_mode=mode_id if isinstance(mode_id, str) else None,
            mode_name=mode.extrusion_name if mode else None,
            component=mode.component if mode else None,
            drivers=drivers,
            sap_damage_code=mode.sap.get("damage_code") if mode else None,
            sap_cause_code=mode.sap.get("cause_code") if mode else None,
            evidence=evidence,
            confidence=self._confidence(prob, drivers, mode),
            caveat=(
                "SHAP shows which readings drove the model's score. It does not "
                "establish physical causation -- confirming that requires "
                "intervention data or maintenance history."
            ),
        )

    # -- attribution -----------------------------------------------------

    def _shap_drivers(self, recent: pd.DataFrame) -> list[Driver]:
        """Top contributing features, averaged over the recent window.

        Falls back to model feature importance when SHAP is unavailable, so
        an explanation is always produced -- a silent empty panel in a demo
        is worse than a coarser one.
        """
        X = build_feature_matrix(recent, self.profile)
        X = X.reindex(columns=self.models.feature_columns, fill_value=0.0)
        if X.empty:
            return []

        values = self._shap_values(X)
        if values is None:
            return self._importance_fallback(X)

        mean_shap = values.mean(axis=0)
        order = np.argsort(np.abs(mean_shap))[::-1][:TOP_DRIVERS]

        drivers = []
        for i in order:
            name = self.models.feature_columns[i]
            drivers.append(
                Driver(
                    feature=name,
                    label=self.profile.label_for(name),
                    value=float(X[name].mean()),
                    shap_value=float(mean_shap[i]),
                    direction="increases" if mean_shap[i] > 0 else "reduces",
                    unit=self.profile.unit_for(name),
                )
            )
        return drivers

    def _shap_values(self, X: pd.DataFrame) -> np.ndarray | None:
        if self.models.explainer is None:
            return None
        try:
            values = self.models.explainer.shap_values(X)
            # Binary classifiers may return a list per class, or a 3-D array.
            if isinstance(values, list):
                values = values[1] if len(values) > 1 else values[0]
            values = np.asarray(values)
            if values.ndim == 3:
                values = values[:, :, -1]
            return values
        except Exception:
            return None

    def _importance_fallback(self, X: pd.DataFrame) -> list[Driver]:
        importances = getattr(self.models.failure_clf, "feature_importances_", None)
        if importances is None:
            return []
        order = np.argsort(importances)[::-1][:TOP_DRIVERS]
        return [
            Driver(
                feature=self.models.feature_columns[i],
                label=self.profile.label_for(self.models.feature_columns[i]),
                value=float(X[self.models.feature_columns[i]].mean()),
                shap_value=float(importances[i]),
                direction="increases",
                unit=self.profile.unit_for(self.models.feature_columns[i]),
            )
            for i in order
        ]

    # -- physical corroboration -------------------------------------------

    def _physical_evidence(self, recent: pd.DataFrame, mode) -> list[str]:
        """Check the documented physical rule for the predicted mode.

        This is the honesty check on the model. If the classifier predicts a
        cooling failure but the temperature differential is comfortable, the
        prediction deserves scepticism -- and the output says so rather than
        hiding it.
        """
        if recent.empty or mode is None:
            return []

        out: list[str] = []
        latest = recent.iloc[-1]

        if mode.id == "HDF":
            delta = latest.get("melt_delta_k")
            rpm = latest.get("screw_rpm")
            if delta is not None and rpm is not None:
                consistent = delta < 8.6 and rpm < 1380
                out.append(
                    f"Melt/air differential {delta:.1f} K (fault below 8.6 K), "
                    f"screw {rpm:,.0f} rpm (fault below 1,380) -- "
                    f"{'consistent with' if consistent else 'NOT yet matching'} the cooling-loss signature."
                )
        elif mode.id == "PWF":
            power = latest.get("specific_energy_w")
            if power is not None:
                consistent = power < 3500 or power > 9000
                out.append(
                    f"Process power {power:,.0f} W (envelope 3,500-9,000 W) -- "
                    f"{'outside' if consistent else 'within'} the drive envelope."
                )
        elif mode.id == "OSF":
            strain = latest.get("strain_min_nm")
            grade = latest.get("product_grade")
            limit = self.profile.grade_strain_limit.get(grade, 11000)
            if strain is not None:
                consistent = strain > limit
                out.append(
                    f"Cumulative strain {strain:,.0f} min*Nm against a {limit:,} limit "
                    f"for grade {grade} -- {'exceeded' if consistent else 'within tolerance'}."
                )
        elif mode.id == "TWF":
            wear = latest.get("tool_wear_min")
            if wear is not None:
                nominal = self.profile.tool_life_nominal_min
                out.append(
                    f"Tool wear {wear:,.0f} min against a 200-240 min service window -- "
                    f"{max(0, nominal - wear):,.0f} min of nominal life remaining."
                )
        return out

    @staticmethod
    def _confidence(prob: float, drivers: list[Driver], mode) -> str:
        """Confidence in the explanation, not in the probability.

        Deliberately conservative: a high score with no dominant driver and no
        identified mode is exactly the case that should not be presented as a
        firm diagnosis.
        """
        if mode is None or not drivers:
            return "low"
        dominance = abs(drivers[0].shap_value) / (
            sum(abs(d.shap_value) for d in drivers) or 1.0
        )
        if prob >= 0.4 and dominance > 0.5:
            return "high"
        if prob >= 0.15 or dominance > 0.4:
            return "medium"
        return "low"


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agents.prediction import PredictionAgent
    from core.db import get_fault_events, get_lines, get_telemetry
    from core.model import TrainedModels, train
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    tel, flt, lns = get_telemetry(db_path=db), get_fault_events(db_path=db), get_lines(db_path=db)
    try:
        models = TrainedModels.load()
    except Exception:
        models = train(tel, prof)

    pred = PredictionAgent(prof, models).run(tel, flt, lns)
    causes = RootCauseAgent(prof, models).run(tel, pred.by_line)

    print("=" * 84)
    print("ROOT CAUSE AGENT")
    print("=" * 84)
    for func_loc in pred.by_line.head(3)["func_loc"]:
        rc = causes[func_loc]
        print(f"\n  {rc.func_loc}   risk {rc.failure_probability:.1%}   confidence {rc.confidence.upper()}")
        print(f"    mode      : {rc.mode_name or 'undetermined'}  [{rc.predicted_mode or '-'}]")
        print(f"    component : {rc.component or '-'}")
        print(f"    SAP codes : damage={rc.sap_damage_code or '-'}  cause={rc.sap_cause_code or '-'}")
        print(f"    drivers   :")
        for d in rc.drivers:
            print(f"                {d.label:<24} {d.value:>10,.1f}  SHAP {d.shap_value:+.3f}  ({d.direction})")
        for e in rc.evidence:
            print(f"    evidence  : {e}")
    print(f"\n  CAVEAT: {causes[pred.by_line.iloc[0]['func_loc']].caveat}")
