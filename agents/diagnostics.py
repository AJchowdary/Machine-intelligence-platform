"""Diagnostics Agent.

Answers "what is happening?" -- the descriptive layer everything else builds on.

Two distinct data types, analysed differently and deliberately kept apart:

  * CONTINUOUS TELEMETRY -> fleet and per-line KPIs, availability, utilisation
  * DISCRETE FAULT EVENTS -> Pareto, MTTR, chatter, alert burden

The fault analytics are the part most demos skip and the part plants care most
about, because fault codes are data they already have and cost nothing new to
collect.

Deterministic core: every figure here is arithmetic over SQL results.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.profile import MachineProfile

# A code firing more than this many times per hour on one line is chattering,
# not reporting.
CHATTER_EVENTS_PER_HOUR = 2.0
# Below this acknowledgement rate, operators have effectively tuned it out.
CHATTER_ACK_RATE = 0.5


@dataclass
class FleetKPIs:
    lines: int
    plants: int
    observations: int
    failures: int
    failure_rate: float
    total_downtime_min: float
    fault_events: int
    real_faults: int
    nuisance_alarms: int
    actionable_share: float
    span_hours: float
    alerts_per_week: float
    availability: float

    def as_dict(self) -> dict[str, float | int]:
        return self.__dict__.copy()


@dataclass
class DiagnosticsResult:
    fleet: FleetKPIs
    by_line: pd.DataFrame
    by_plant: pd.DataFrame
    pareto: pd.DataFrame
    chatter: pd.DataFrame
    headlines: list[str] = field(default_factory=list)


# The columns fault_pareto always produces, empty or not.
PARETO_COLUMNS = [
    "fault_code", "severity", "is_nuisance", "events", "downtime_min",
    "mean_duration_min", "ack_rate", "downtime_share", "cumulative_share",
    "event_share", "mttr_hours", "component", "action",
]


class DiagnosticsAgent:
    """Descriptive analytics over telemetry and fault events."""

    name = "Diagnostics"

    def __init__(self, profile: MachineProfile):
        self.profile = profile

    # -- entry point -----------------------------------------------------

    def run(
        self, telemetry: pd.DataFrame, faults: pd.DataFrame, lines: pd.DataFrame
    ) -> DiagnosticsResult:
        fleet = self.fleet_kpis(telemetry, faults, lines)
        by_line = self.per_line_kpis(telemetry, faults, lines)
        by_plant = self.per_plant_kpis(by_line)
        pareto = self.fault_pareto(faults)
        chatter = self.detect_chatter(faults, fleet.span_hours, fleet.lines)
        headlines = self.headlines(fleet, by_line, pareto, chatter)
        return DiagnosticsResult(fleet, by_line, by_plant, pareto, chatter, headlines)

    # -- fleet -----------------------------------------------------------

    def fleet_kpis(
        self, telemetry: pd.DataFrame, faults: pd.DataFrame, lines: pd.DataFrame
    ) -> FleetKPIs:
        span_hours = self._span_hours(telemetry)
        real = faults[faults["is_nuisance"] == 0]
        nuisance = faults[faults["is_nuisance"] == 1]
        downtime = float(faults["duration_min"].sum())

        # Availability proxy: uptime lost to fault downtime across the fleet.
        # Labelled a proxy because true availability needs planned production
        # time, which telemetry alone does not provide.
        line_hours = span_hours * max(len(lines), 1)
        availability = (
            1.0 - (downtime / 60.0) / line_hours if line_hours > 0 else float("nan")
        )

        return FleetKPIs(
            lines=int(len(lines)),
            plants=int(lines["plant_id"].nunique()) if "plant_id" in lines else 0,
            observations=int(len(telemetry)),
            failures=int(telemetry["failure"].sum()) if "failure" in telemetry else 0,
            failure_rate=float(telemetry["failure"].mean()) if "failure" in telemetry else 0.0,
            total_downtime_min=downtime,
            fault_events=int(len(faults)),
            real_faults=int(len(real)),
            nuisance_alarms=int(len(nuisance)),
            actionable_share=float(len(real) / len(faults)) if len(faults) else 0.0,
            span_hours=span_hours,
            alerts_per_week=float(len(faults) / span_hours * 168) if span_hours > 0 else 0.0,
            availability=float(np.clip(availability, 0.0, 1.0)),
        )

    @staticmethod
    def _span_hours(telemetry: pd.DataFrame) -> float:
        if "ts" not in telemetry.columns or telemetry.empty:
            return 0.0
        ts = pd.to_datetime(telemetry["ts"], format="mixed", errors="coerce").dropna()
        if ts.empty:
            return 0.0
        return max((ts.max() - ts.min()).total_seconds() / 3600.0, 1e-9)

    # -- per line / plant ------------------------------------------------

    def per_line_kpis(
        self, telemetry: pd.DataFrame, faults: pd.DataFrame, lines: pd.DataFrame
    ) -> pd.DataFrame:
        primary = self.profile.primary_signal
        agg = {
            "observations": ("failure", "size"),
            "failures": ("failure", "sum"),
        }
        if primary and primary.name in telemetry.columns:
            agg["mean_primary"] = (primary.name, "mean")
            agg["max_primary"] = (primary.name, "max")
        if "tool_wear_min" in telemetry.columns:
            agg["max_tool_wear"] = ("tool_wear_min", "max")
            agg["current_tool_wear"] = ("tool_wear_min", "last")

        stats = telemetry.groupby("func_loc").agg(**agg).reset_index()
        stats["failure_rate"] = stats["failures"] / stats["observations"]

        real = faults[faults["is_nuisance"] == 0]
        fault_stats = (
            faults.groupby("func_loc")
            .agg(
                fault_events=("event_id", "count"),
                downtime_min=("duration_min", "sum"),
            )
            .reset_index()
        )
        real_stats = (
            real.groupby("func_loc")
            .agg(
                real_faults=("event_id", "count"),
                real_downtime_min=("duration_min", "sum"),
            )
            .reset_index()
        )

        out = lines.merge(stats, on="func_loc", how="left")
        out = out.merge(fault_stats, on="func_loc", how="left")
        out = out.merge(real_stats, on="func_loc", how="left")

        numeric = out.select_dtypes(include="number").columns
        out[numeric] = out[numeric].fillna(0)

        # MTBF proxy: observations between failures, converted to hours.
        from core.db import OBSERVATION_INTERVAL_MIN
        interval_h = OBSERVATION_INTERVAL_MIN / 60
        out["mtbf_hours"] = np.where(
            out["failures"] > 0,
            out["observations"] * interval_h / out["failures"],
            np.inf,
        )
        return out.sort_values("failure_rate", ascending=False).reset_index(drop=True)

    @staticmethod
    def per_plant_kpis(by_line: pd.DataFrame) -> pd.DataFrame:
        out = (
            by_line.groupby(["plant_id", "plant_name"])
            .agg(
                lines=("func_loc", "count"),
                observations=("observations", "sum"),
                failures=("failures", "sum"),
                real_faults=("real_faults", "sum"),
                downtime_min=("downtime_min", "sum"),
                real_downtime_min=("real_downtime_min", "sum"),
            )
            .reset_index()
        )
        out["failure_rate"] = out["failures"] / out["observations"].replace(0, np.nan)
        return out.sort_values("failure_rate", ascending=False).reset_index(drop=True)

    # -- fault analytics -------------------------------------------------

    def fault_pareto(self, faults: pd.DataFrame) -> pd.DataFrame:
        """Rank fault codes by downtime minutes, not by event count.

        The distinction matters enormously. Ranking by count surfaces whichever
        nuisance alarm is noisiest; ranking by downtime surfaces what actually
        costs production. Plants that rank by count end up optimising noise.
        """
        if faults.empty:
            # Return the SHAPE, not just emptiness. A bare DataFrame() has no
            # columns, so every downstream consumer that reads df["is_nuisance"]
            # raises KeyError on a plant that simply had no faults. Callers
            # should be able to ask "is it empty?" without also having to guess
            # what it would have contained.
            return pd.DataFrame(columns=PARETO_COLUMNS)

        out = (
            faults.groupby(["fault_code", "severity", "is_nuisance"])
            .agg(
                events=("event_id", "count"),
                downtime_min=("duration_min", "sum"),
                mean_duration_min=("duration_min", "mean"),
                ack_rate=("acknowledged", "mean"),
            )
            .reset_index()
            .sort_values("downtime_min", ascending=False)
        )

        total = out["downtime_min"].sum()
        out["downtime_share"] = out["downtime_min"] / total if total else 0.0
        out["cumulative_share"] = out["downtime_share"].cumsum()
        out["event_share"] = out["events"] / out["events"].sum()

        # MTTR per code -- mean time to restore, in hours.
        out["mttr_hours"] = out["mean_duration_min"] / 60.0

        # Attach the component each real fault code implicates.
        components, actions = [], []
        for code in out["fault_code"]:
            mode = self.profile.mode_by_fault_code(code)
            components.append(mode.component if mode else "-")
            actions.append(mode.action if mode else "-")
        out["component"] = components
        out["action"] = actions
        return out.reset_index(drop=True)

    def detect_chatter(
        self, faults: pd.DataFrame, span_hours: float, n_lines: int
    ) -> pd.DataFrame:
        """Identify codes that fire constantly and get ignored.

        Chattering alarms are the mechanism of alert fatigue: a technician who
        sees a code 40 times a shift stops reading it, and then misses the one
        time it mattered. Two signals together -- high rate AND low
        acknowledgement -- are far more reliable than either alone.
        """
        if faults.empty or span_hours <= 0:
            return pd.DataFrame()

        stats = (
            faults.groupby("fault_code")
            .agg(
                events=("event_id", "count"),
                ack_rate=("acknowledged", "mean"),
                downtime_min=("duration_min", "sum"),
                is_nuisance=("is_nuisance", "max"),
            )
            .reset_index()
        )
        stats["events_per_hour_per_line"] = stats["events"] / span_hours / max(n_lines, 1)
        stats["is_chattering"] = (
            stats["events_per_hour_per_line"] >= CHATTER_EVENTS_PER_HOUR / 100
        ) & (stats["ack_rate"] < CHATTER_ACK_RATE)

        return (
            stats[stats["is_chattering"]]
            .sort_values("events", ascending=False)
            .reset_index(drop=True)
        )

    # -- narrative hooks -------------------------------------------------

    def headlines(
        self,
        fleet: FleetKPIs,
        by_line: pd.DataFrame,
        pareto: pd.DataFrame,
        chatter: pd.DataFrame,
    ) -> list[str]:
        """Factual one-liners. The Synthesis agent turns these into prose --
        it never invents the numbers."""
        out: list[str] = []

        out.append(
            f"{fleet.lines} lines across {fleet.plants} plants, "
            f"{fleet.observations:,} observations over {fleet.span_hours:,.0f} hours."
        )
        out.append(
            f"{fleet.failures:,} failure observations ({fleet.failure_rate:.2%}); "
            f"availability proxy {fleet.availability:.1%}."
        )

        if not pareto.empty:
            top = pareto.head(3)
            share = top["downtime_share"].sum()
            out.append(
                f"Top 3 fault codes ({', '.join(top['fault_code'])}) account for "
                f"{share:.0%} of all downtime minutes."
            )

        if fleet.fault_events:
            out.append(
                f"{fleet.fault_events:,} alerts ({fleet.alerts_per_week:,.0f}/week) of which "
                f"{fleet.actionable_share:.1%} are actionable -- "
                f"{fleet.nuisance_alarms:,} are nuisance alarms."
            )

        if not pareto.empty:
            nuis = pareto[pareto["is_nuisance"] == 1]
            if not nuis.empty:
                out.append(
                    f"Nuisance alarms are {nuis['event_share'].sum():.0%} of all events but only "
                    f"{nuis['downtime_share'].sum():.0%} of downtime minutes."
                )

        if not chatter.empty:
            worst = chatter.iloc[0]
            out.append(
                f"{len(chatter)} chattering code(s); worst is {worst['fault_code']} "
                f"({int(worst['events']):,} events, {worst['ack_rate']:.0%} acknowledged)."
            )

        if not by_line.empty:
            worst_line = by_line.iloc[0]
            out.append(
                f"Highest failure rate: {worst_line['func_loc']} at "
                f"{worst_line['failure_rate']:.2%} ({int(worst_line['failures'])} failures)."
            )
        return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_fault_events, get_lines, get_telemetry
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    res = DiagnosticsAgent(prof).run(
        get_telemetry(db_path=db), get_fault_events(db_path=db), get_lines(db_path=db)
    )

    print("=" * 82)
    print("DIAGNOSTICS AGENT")
    print("=" * 82)
    for line in res.headlines:
        print(f"  - {line}")

    print("\n  FAULT PARETO (by downtime minutes)")
    print("  " + "-" * 78)
    cols = ["fault_code", "events", "downtime_min", "downtime_share",
            "cumulative_share", "mttr_hours", "component"]
    show = res.pareto[cols].copy()
    show["downtime_min"] = show["downtime_min"].map("{:,.0f}".format)
    show["downtime_share"] = show["downtime_share"].map("{:.1%}".format)
    show["cumulative_share"] = show["cumulative_share"].map("{:.1%}".format)
    show["mttr_hours"] = show["mttr_hours"].map("{:.1f}".format)
    print(show.head(8).to_string(index=False))

    print("\n  CHATTERING CODES")
    print("  " + "-" * 78)
    if res.chatter.empty:
        print("   none")
    else:
        c = res.chatter[["fault_code", "events", "ack_rate", "downtime_min"]].copy()
        c["ack_rate"] = c["ack_rate"].map("{:.0%}".format)
        c["downtime_min"] = c["downtime_min"].map("{:,.0f}".format)
        print(c.head(6).to_string(index=False))

    print("\n  WORST LINES")
    print("  " + "-" * 78)
    b = res.by_line[["func_loc", "plant_name", "observations", "failures",
                     "failure_rate", "real_faults", "downtime_min"]].head(5).copy()
    b["failure_rate"] = b["failure_rate"].map("{:.2%}".format)
    b["downtime_min"] = b["downtime_min"].map("{:,.0f}".format)
    print(b.to_string(index=False))

    print("\n  BY PLANT")
    print("  " + "-" * 78)
    p = res.by_plant[["plant_name", "lines", "failures", "failure_rate", "real_downtime_min"]].copy()
    p["failure_rate"] = p["failure_rate"].map("{:.2%}".format)
    p["real_downtime_min"] = p["real_downtime_min"].map("{:,.0f}".format)
    print(p.to_string(index=False))
