"""Maintenance Planner Agent.

Answers "so what do we do?" -- and this is the agent that decides whether the
whole system is worth anything.

Industry research is consistent on this point: predictive maintenance platforms
are not judged on detection accuracy but on how fast they turn data into a
closed-loop maintenance action. A system that reports "vibration elevated"
without saying what to do produces what one source calls systemic trust
failure: technicians stop reacting, and the programme is abandoned.

So the output here is not a risk score. It is a draft SAP PM maintenance
notification -- functional location, equipment, priority, damage code, cause
code, required-by date, estimated cost -- ready for a planner to review and
release. Novolex runs SAP S/4HANA, so this lands in the system they already
operate rather than in another dashboard nobody opens.

The agent also owns the alert budget: the explicit precision/volume tradeoff
that determines how many false dispatches the plant absorbs per failure caught.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from typing import Any

import numpy as np
import pandas as pd

from agents.root_cause import RootCause
from core.model import TrainedModels, alert_budget_curve
from core.profile import MachineProfile

# SAP PM priorities. Mapped from risk tier and urgency rather than invented.
SAP_PRIORITY = {
    "critical": (1, "Very high -- immediate"),
    "warning": (2, "High -- within 72h"),
    "healthy": (4, "Low -- routine"),
}


@dataclass
class MaintenanceNotification:
    """A draft SAP PM notification.

    Field names deliberately mirror SAP PM so a planner recognises it on
    sight and could paste it straight into IW21.
    """

    notification_type: str
    functional_location: str
    equipment: str
    short_text: str
    priority: int
    priority_text: str
    required_start: str
    required_end: str
    damage_code: str
    cause_code: str
    planner_group: str
    long_text: str
    # Supporting economics -- not SAP fields, shown alongside.
    failure_probability: float
    confidence: str
    estimated_cost_if_ignored: float
    estimated_cost_to_act: float
    net_benefit: float
    recommendation: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    def render(self) -> str:
        return (
            f"SAP PM NOTIFICATION (DRAFT)\n"
            f"  Type              {self.notification_type}\n"
            f"  Functional loc.   {self.functional_location}\n"
            f"  Equipment         {self.equipment}\n"
            f"  Short text        {self.short_text}\n"
            f"  Priority          {self.priority} ({self.priority_text})\n"
            f"  Required start    {self.required_start}\n"
            f"  Required end      {self.required_end}\n"
            f"  Damage code       {self.damage_code}\n"
            f"  Cause code        {self.cause_code}\n"
            f"  Planner group     {self.planner_group}\n"
            f"  ---\n"
            f"  {self.long_text}"
        )


@dataclass
class PlannerResult:
    notifications: list[MaintenanceNotification] = field(default_factory=list)
    budget_curve: pd.DataFrame = field(default_factory=pd.DataFrame)
    headlines: list[str] = field(default_factory=list)
    total_exposure: float = 0.0
    total_action_cost: float = 0.0

    def to_frame(self) -> pd.DataFrame:
        if not self.notifications:
            return pd.DataFrame()
        return pd.DataFrame([n.as_dict() for n in self.notifications])


class MaintenancePlannerAgent:
    """Turns predictions into actionable, costed, SAP-shaped work."""

    name = "Maintenance Planner"

    def __init__(
        self,
        profile: MachineProfile,
        models: TrainedModels,
        cost_model: dict[str, Any] | None = None,
    ):
        self.profile = profile
        self.models = models
        self.cost = dict(cost_model or profile.cost_model)

    # -- entry point -----------------------------------------------------

    def run(
        self,
        by_line: pd.DataFrame,
        causes: dict[str, RootCause],
        scored: pd.DataFrame | None = None,
        span_hours: float = 836.0,
        now: datetime | None = None,
    ) -> PlannerResult:
        now = now or datetime(2026, 7, 6, 8, 0)

        # A model with no predictive power must not generate work orders.
        # Ranking noise and attaching dollar figures to it is worse than
        # producing nothing, because it looks authoritative.
        if not self.models.metrics.has_signal and self.models.failure_clf is not None:
            return PlannerResult(
                notifications=[],
                budget_curve=pd.DataFrame(),
                headlines=[
                    "No maintenance notifications raised.",
                    self.models.metrics.signal_verdict,
                    "Prescribing maintenance from a model with no predictive power "
                    "would attach false authority to noise. Anomaly detection results "
                    "remain valid and are shown separately.",
                ],
                total_exposure=0.0,
                total_action_cost=0.0,
            )

        notifications = []
        for _, row in by_line.iterrows():
            if not row.get("alerting", False):
                continue
            rc = causes.get(row["func_loc"])
            if rc is None:
                continue
            notifications.append(self.draft_notification(row, rc, now))

        notifications.sort(key=lambda n: (-n.net_benefit, n.priority))

        curve = pd.DataFrame()
        if scored is not None and "failure_probability" in scored.columns:
            curve = self._budget_curve(scored, span_hours)

        exposure = sum(n.estimated_cost_if_ignored for n in notifications)
        action_cost = sum(n.estimated_cost_to_act for n in notifications)

        return PlannerResult(
            notifications=notifications,
            budget_curve=curve,
            headlines=self._headlines(notifications, exposure, action_cost, curve),
            total_exposure=exposure,
            total_action_cost=action_cost,
        )

    # -- notification drafting -------------------------------------------

    def draft_notification(
        self, line_row: pd.Series, rc: RootCause, now: datetime
    ) -> MaintenanceNotification:
        prob = float(line_row.get("failure_probability") or 0.0)
        tier = str(line_row.get("risk_tier", "healthy"))
        priority, priority_text = SAP_PRIORITY.get(tier, (4, "Low -- routine"))

        mode = None
        if rc.predicted_mode:
            try:
                mode = self.profile.failure_mode(rc.predicted_mode)
            except KeyError:
                mode = None

        urgency_hours = next(
            (t.urgency_hours for t in self.profile.risk_tiers if t.id == tier), 72
        ) or 72

        service = float(self.cost.get("planned_service_usd", 500))
        failure_cost = float(self.cost.get("unplanned_failure_usd", 12000))
        downtime_rate = float(self.cost.get("downtime_rate_usd_per_hour", 3000))
        repair_hours = float(mode.typical_repair_hours if mode else self.cost.get("mean_repair_hours", 4))

        # Expected cost of doing nothing: probability-weighted repair plus the
        # production lost while the line is down.
        cost_if_ignored = prob * (failure_cost + downtime_rate * repair_hours)
        # Cost of acting: planned service plus only the INCREMENTAL production
        # loss, since planned work is slotted into an existing stoppage.
        planned_factor = float(self.cost.get("planned_downtime_factor", 0.15))
        cost_to_act = service + downtime_rate * repair_hours * planned_factor
        net_benefit = cost_if_ignored - cost_to_act

        component = rc.component or "Extrusion line"
        short_text = (
            f"{component}: {rc.mode_name or 'elevated failure risk'} predicted ({prob:.0%})"
        )[:40]  # SAP short text is 40 characters

        long_text = self._long_text(line_row, rc, prob, cost_if_ignored, cost_to_act, mode)

        recommendation = (
            "Act now -- expected saving exceeds cost of intervention"
            if net_benefit > 0
            else "Monitor -- intervention not yet economically justified"
        )

        return MaintenanceNotification(
            notification_type=(mode.sap.get("notification_type") if mode else "M1"),
            functional_location=line_row["func_loc"],
            equipment=line_row.get("equipment_id", "-"),
            short_text=short_text,
            priority=priority,
            priority_text=priority_text,
            required_start=now.strftime("%Y-%m-%d %H:%M"),
            required_end=(now + timedelta(hours=urgency_hours)).strftime("%Y-%m-%d %H:%M"),
            damage_code=rc.sap_damage_code or "UNKNOWN",
            cause_code=rc.sap_cause_code or "UNKNOWN",
            planner_group=(mode.sap.get("planner_group") if mode else "EXT"),
            long_text=long_text,
            failure_probability=prob,
            confidence=rc.confidence,
            estimated_cost_if_ignored=cost_if_ignored,
            estimated_cost_to_act=cost_to_act,
            net_benefit=net_benefit,
            recommendation=recommendation,
        )

    def _long_text(
        self,
        line_row: pd.Series,
        rc: RootCause,
        prob: float,
        cost_if_ignored: float,
        cost_to_act: float,
        mode,
    ) -> str:
        lines = [
            f"PREDICTED FAILURE RISK: {prob:.1%} (model confidence: {rc.confidence}).",
            "",
            f"Predicted mode: {rc.mode_name or 'undetermined'}",
            f"Implicated component: {rc.component or 'undetermined'}",
            "",
            "CONTRIBUTING READINGS:",
        ]
        for d in rc.drivers:
            lines.append(f"  - {d.describe()}")

        if rc.evidence:
            lines += ["", "PHYSICAL CHECK:"]
            lines += [f"  - {e}" for e in rc.evidence]

        wear = line_row.get("current_tool_wear")
        if wear is not None and not pd.isna(wear):
            nominal = self.profile.tool_life_nominal_min
            lines += ["", f"Tool wear: {wear:,.0f} min "
                          f"({max(0, nominal - wear):,.0f} min to nominal service point)."]

        if mode:
            lines += ["", f"RECOMMENDED ACTION: {mode.action}",
                      f"Typical repair time: {mode.typical_repair_hours:.0f} h."]

        lines += [
            "",
            "ECONOMICS:",
            f"  Expected cost if ignored : ${cost_if_ignored:,.0f}",
            f"  Estimated cost to act    : ${cost_to_act:,.0f}",
            f"  Net benefit of acting    : ${cost_if_ignored - cost_to_act:,.0f}",
            "",
            f"NOTE: {rc.caveat}",
            "Generated by predictive model -- review before release.",
        ]
        return "\n".join(lines)

    # -- alert budget ----------------------------------------------------

    def _budget_curve(self, scored: pd.DataFrame, span_hours: float) -> pd.DataFrame:
        """Alert volume vs. precision vs. missed failures, per threshold.

        The single most-neglected control in predictive maintenance. Alert
        fatigue -- teams receiving thousands of alerts weekly with a few
        percent actionable -- is the documented primary cause of these
        programmes being abandoned. Making the tradeoff visible and adjustable
        is the difference between a system that gets used and one that gets
        ignored.
        """
        # Prefer the held-out split carried on the model. Falling back to the
        # full scored frame would evaluate thresholds on training data and
        # produce an optimum that contradicts the model's own threshold.
        if self.models.test_y is not None and self.models.test_proba is not None:
            return alert_budget_curve(
                self.models.test_y, self.models.test_proba, span_hours * 0.25, self.cost
            )
        if "failure" not in scored.columns:
            return pd.DataFrame()
        return alert_budget_curve(
            scored["failure"].to_numpy(),
            scored["failure_probability"].to_numpy(),
            span_hours,
            self.cost,
        )

    def budget_at(self, curve: pd.DataFrame, threshold: float) -> dict[str, float]:
        """Read the tradeoff at one threshold -- what the UI slider displays."""
        if curve.empty:
            return {}
        idx = (curve["threshold"] - threshold).abs().idxmin()
        return curve.loc[idx].to_dict()

    # -- narrative -------------------------------------------------------

    def _headlines(
        self,
        notifications: list[MaintenanceNotification],
        exposure: float,
        action_cost: float,
        curve: pd.DataFrame,
    ) -> list[str]:
        out: list[str] = []
        if not notifications:
            out.append("No lines above the alerting threshold. No notifications raised.")
            return out

        out.append(
            f"{len(notifications)} maintenance notification(s) drafted for SAP PM."
        )
        top = notifications[0]
        out.append(
            f"Highest priority: {top.functional_location} -- {top.short_text} "
            f"(priority {top.priority}, required by {top.required_end})."
        )
        out.append(
            f"Total exposure if ignored ${exposure:,.0f} against ${action_cost:,.0f} "
            f"to act -- net benefit ${exposure - action_cost:,.0f}."
        )
        if not curve.empty:
            best = curve.loc[curve["expected_cost"].idxmin()]
            out.append(
                f"Cost-optimal alert budget: {best['alerts_per_week']:.0f} alerts/week "
                f"at {best['precision']:.0%} precision, {int(best['missed_failures'])} missed."
            )
        return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from agents.prediction import PredictionAgent
    from agents.root_cause import RootCauseAgent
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

    scored = pred.scored.merge(
        tel[["ts", "func_loc", "failure"]], on=["ts", "func_loc"], how="left"
    )
    result = MaintenancePlannerAgent(prof, models).run(
        pred.by_line, causes, scored, span_hours=836.0
    )

    print("=" * 78)
    print("MAINTENANCE PLANNER AGENT")
    print("=" * 78)
    for h in result.headlines:
        print(f"  - {h}")

    for n in result.notifications:
        print()
        print(n.render())
        print(f"  RECOMMENDATION: {n.recommendation}")

    if not result.budget_curve.empty:
        print("\n" + "=" * 78)
        print("ALERT BUDGET CURVE")
        print("=" * 78)
        c = result.budget_curve
        show = c[c["threshold"].isin([0.04, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90])].copy()
        show = show[["threshold", "alerts_per_week", "precision", "recall",
                     "missed_failures", "false_alarms", "expected_cost"]]
        show["alerts_per_week"] = show["alerts_per_week"].map("{:.0f}".format)
        show["precision"] = show["precision"].map("{:.0%}".format)
        show["recall"] = show["recall"].map("{:.0%}".format)
        show["expected_cost"] = show["expected_cost"].map("${:,.0f}".format)
        print(show.to_string(index=False))
