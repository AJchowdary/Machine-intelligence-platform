"""Prediction Agent.

Answers "what is about to happen?" at two different time horizons, which are
worth keeping distinct because they are honestly different claims:

  CURRENT RISK  -- point-in-time scoring. "This operating state produces
                   failures." No time horizon is claimed, because the source
                   data is independent observations, not run-to-failure
                   histories.

  LEAD TIME     -- mined from the fault event log. "Code X precedes a line
                   stop N% of the time, a median of M minutes ahead." This IS
                   a genuine time-ahead signal, and it is built entirely from
                   fault codes the plant already collects -- no new sensors,
                   no capex.

The second is the more valuable claim for a plant that already has PLCs.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from core.model import TrainedModels, score
from core.profile import MachineProfile

# How far back to look for a precursor code before a stop.
LEAD_WINDOW_HOURS = 8
# Minimum occurrences before a lead-time claim is trustworthy.
MIN_PRECURSOR_SUPPORT = 20


@dataclass
class LinePrediction:
    func_loc: str
    plant_name: str
    failure_probability: float
    risk_tier: str
    risk_label: str
    predicted_mode: str | None
    anomaly_share: float
    max_anomaly_score: float
    current_tool_wear: float
    tool_life_remaining: float
    observations: int
    alerting: bool


@dataclass
class PredictionResult:
    by_line: pd.DataFrame
    scored: pd.DataFrame
    lead_times: pd.DataFrame
    threshold: float
    headlines: list[str] = field(default_factory=list)

    def top_risks(self, n: int = 5) -> pd.DataFrame:
        return self.by_line.head(n)


class PredictionAgent:
    """Scores the fleet and mines precursor lead times."""

    name = "Prediction"

    def __init__(self, profile: MachineProfile, models: TrainedModels):
        self.profile = profile
        self.models = models

    def run(self, telemetry: pd.DataFrame, faults: pd.DataFrame, lines: pd.DataFrame) -> PredictionResult:
        scored = score(self.models, telemetry, self.profile)
        by_line = self._aggregate_by_line(scored, telemetry, lines)
        lead_times = self.mine_lead_times(faults)
        headlines = self._headlines(by_line, lead_times)
        return PredictionResult(by_line, scored, lead_times, self.models.threshold, headlines)

    # -- per line --------------------------------------------------------

    def _aggregate_by_line(
        self, scored: pd.DataFrame, telemetry: pd.DataFrame, lines: pd.DataFrame
    ) -> pd.DataFrame:
        """Roll observation-level scores up to a current state per line.

        Uses the recent tail rather than the whole history: a line that ran
        badly three weeks ago and has since been serviced is not currently at
        risk, and averaging over everything would hide that.
        """
        merged = scored.copy()
        if "ts" in merged.columns:
            merged = merged.sort_values(["func_loc", "ts"])

        recent = merged.groupby("func_loc").tail(48)  # last ~48 hours

        # Per-unit risk is the 90th percentile of recent observation
        # probabilities, not the mean.
        #
        # The mean is wrong and it is wrong in a dangerous direction. A machine
        # sitting in a failure-producing state 10% of the time averages ~0.10 and
        # never clears a threshold above that -- so a genuinely at-risk machine
        # reads as healthy. The 90th percentile answers "when this machine is at
        # its worst, how bad is it?", while still ignoring a single freak reading.
        agg = (
            recent.groupby("func_loc")
            .agg(
                failure_probability=("failure_probability", lambda s: float(s.quantile(0.90))),
                mean_probability=("failure_probability", "mean"),
                peak_probability=("failure_probability", "max"),
                share_above_threshold=(
                    "failure_probability",
                    lambda s: float((s >= self.models.threshold).mean()),
                ),
                anomaly_share=("is_anomaly", "mean"),
                max_anomaly_score=("anomaly_score", "max"),
                observations=("failure_probability", "size"),
            )
            .reset_index()
        )

        # Most frequent predicted mode among the recent at-risk observations.
        at_risk = recent[recent["failure_probability"] >= self.models.threshold]
        if not at_risk.empty and at_risk["predicted_mode"].notna().any():
            modes = (
                at_risk.dropna(subset=["predicted_mode"])
                .groupby("func_loc")["predicted_mode"]
                .agg(lambda s: s.value_counts().index[0])
                .reset_index()
            )
            agg = agg.merge(modes, on="func_loc", how="left")
        else:
            agg["predicted_mode"] = None

        # Current tool state, from the latest reading.
        if "tool_wear_min" in telemetry.columns:
            wear = (
                telemetry.sort_values("ts")
                .groupby("func_loc")
                .agg(current_tool_wear=("tool_wear_min", "last"))
                .reset_index()
            )
            agg = agg.merge(wear, on="func_loc", how="left")
            agg["tool_life_remaining"] = (
                self.profile.tool_life_nominal_min - agg["current_tool_wear"]
            )
        else:
            agg["current_tool_wear"] = np.nan
            agg["tool_life_remaining"] = np.nan

        out = lines.merge(agg, on="func_loc", how="left")

        # Tiering. The 'healthy' boundary is the cost-optimal alerting
        # threshold, not a round number -- so 'healthy' means precisely
        # "below the level at which acting is economically justified".
        tiers, labels = [], []
        for p in out["failure_probability"].fillna(0.0):
            tier = self.profile.risk_tier(float(p))
            if tier.id == "healthy" and p >= self.models.threshold:
                tier = next(t for t in self.profile.risk_tiers if t.id == "warning")
            tiers.append(tier.id)
            labels.append(tier.label)
        out["risk_tier"] = tiers
        out["risk_label"] = labels
        out["alerting"] = out["failure_probability"].fillna(0.0) >= self.models.threshold

        return out.sort_values("failure_probability", ascending=False).reset_index(drop=True)

    # -- lead time mining ------------------------------------------------

    def mine_lead_times(self, faults: pd.DataFrame) -> pd.DataFrame:
        """Which codes precede a line stop, how often, and how far ahead.

        For each candidate precursor code, measures:
          precision  -- P(a stop follows within the window | this code fired)
          recall     -- share of all stops that had this precursor
          lead time  -- median minutes between precursor and stop

        Precision alone is misleading: a code that fires once and happens to
        precede a stop looks perfect. Support and recall are reported so a
        weak signal cannot masquerade as a strong one.
        """
        if faults.empty:
            return pd.DataFrame()

        df = faults.copy()
        df["_ts"] = pd.to_datetime(df["ts"], format="mixed")

        stop_codes = {m.fault_code for m in self.profile.failure_modes}
        stops = df[df["fault_code"].isin(stop_codes)]
        if stops.empty:
            return pd.DataFrame()

        window = pd.Timedelta(hours=LEAD_WINDOW_HOURS)
        rows = []

        for code in df["fault_code"].unique():
            if code in stop_codes:
                continue  # a stop is not its own precursor

            occurrences = df[df["fault_code"] == code]
            if len(occurrences) < MIN_PRECURSOR_SUPPORT:
                continue

            followed, leads = 0, []
            for func_loc, group in occurrences.groupby("func_loc"):
                line_stops = stops[stops["func_loc"] == func_loc]["_ts"].sort_values()
                if line_stops.empty:
                    continue
                stop_array = line_stops.to_numpy()
                for t in group["_ts"]:
                    later = stop_array[stop_array > np.datetime64(t)]
                    if len(later) and (later[0] - np.datetime64(t)) <= window.to_timedelta64():
                        followed += 1
                        leads.append((later[0] - np.datetime64(t)) / np.timedelta64(1, "m"))

            if not leads:
                continue

            # How many distinct stops had this precursor beforehand.
            covered = 0
            for func_loc, group in stops.groupby("func_loc"):
                pre = occurrences[occurrences["func_loc"] == func_loc]["_ts"].to_numpy()
                for t in group["_ts"]:
                    prior = pre[(pre < np.datetime64(t)) & (pre >= np.datetime64(t) - window.to_timedelta64())]
                    if len(prior):
                        covered += 1

            rows.append(
                {
                    "precursor_code": code,
                    "occurrences": len(occurrences),
                    "followed_by_stop": followed,
                    "precision": followed / len(occurrences),
                    "stops_covered": covered,
                    "recall": covered / len(stops),
                    "median_lead_min": float(np.median(leads)),
                    "p25_lead_min": float(np.percentile(leads, 25)),
                }
            )

        if not rows:
            return pd.DataFrame()

        out = pd.DataFrame(rows)

        # Base rate: how often ANY random moment is followed by a stop within
        # the window. Without this comparison, precision is meaningless -- if
        # stops are frequent, every code looks predictive.
        base_rate = self._base_rate(df, stops, window)
        out["base_rate"] = base_rate
        out["lift"] = out["precision"] / base_rate if base_rate else 1.0

        # Only a code that fires meaningfully more often before a stop than
        # chance would produce is reported as a precursor. This is the check
        # that stops the analysis from inventing a signal.
        out["is_significant"] = (out["lift"] >= 1.25) & (out["occurrences"] >= MIN_PRECURSOR_SUPPORT)

        return out.sort_values(["is_significant", "lift"], ascending=False).reset_index(drop=True)

    @staticmethod
    def _base_rate(df: pd.DataFrame, stops: pd.DataFrame, window: pd.Timedelta, n_samples: int = 4000) -> float:
        """P(a stop occurs within the window after a randomly chosen moment).

        Estimated by sampling random timestamps within each line's active
        period. This is the null hypothesis every precursor claim is tested
        against.
        """
        rng = np.random.default_rng(3)
        hits = 0
        total = 0
        for func_loc, group in df.groupby("func_loc"):
            line_stops = stops[stops["func_loc"] == func_loc]["_ts"].sort_values().to_numpy()
            if len(line_stops) == 0:
                continue
            t_min, t_max = group["_ts"].min().value, group["_ts"].max().value
            if t_max <= t_min:
                continue
            samples = rng.integers(t_min, t_max, n_samples // max(df["func_loc"].nunique(), 1))
            for s in samples:
                s64 = np.datetime64(int(s), "ns")
                later = line_stops[line_stops > s64]
                total += 1
                if len(later) and (later[0] - s64) <= window.to_timedelta64():
                    hits += 1
        return hits / total if total else 0.0

    # -- narrative -------------------------------------------------------

    def _headlines(self, by_line: pd.DataFrame, lead_times: pd.DataFrame) -> list[str]:
        out: list[str] = []

        metrics = self.models.metrics
        if self.models.failure_clf is None:
            out.append(
                "Unsupervised mode — no failure labels. Anomaly detection only; "
                "no failure probabilities are produced."
            )
        elif not metrics.has_signal:
            out.append(f"WARNING: {metrics.signal_verdict}")
        alerting = by_line[by_line["alerting"]]
        out.append(
            f"{len(alerting)} of {len(by_line)} lines are above the alerting threshold "
            f"({self.models.threshold:.3f})."
        )
        if not by_line.empty:
            top = by_line.iloc[0]
            mode = top.get("predicted_mode")
            mode_txt = ""
            if mode:
                fm = self.profile.failure_mode(mode)
                mode_txt = f", predicted mode {fm.extrusion_name} ({fm.component})"
            out.append(
                f"Highest risk: {top['func_loc']} at {top['failure_probability']:.1%}{mode_txt}."
            )
        if not lead_times.empty:
            best = lead_times.iloc[0]
            out.append(
                f"Best precursor: {best['precursor_code']} precedes a stop "
                f"{best['precision']:.0%} of the time, median "
                f"{best['median_lead_min']:.0f} minutes ahead "
                f"({int(best['occurrences'])} occurrences)."
            )
        return out


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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

    res = PredictionAgent(prof, models).run(tel, flt, lns)

    print("=" * 84)
    print("PREDICTION AGENT")
    print("=" * 84)
    for h in res.headlines:
        print(f"  - {h}")

    print("\n  FLEET RISK RANKING")
    print("  " + "-" * 80)
    cols = ["func_loc", "plant_name", "failure_probability", "risk_label",
            "predicted_mode", "anomaly_share", "current_tool_wear", "alerting"]
    show = res.by_line[[c for c in cols if c in res.by_line.columns]].copy()
    show["failure_probability"] = show["failure_probability"].map("{:.1%}".format)
    show["anomaly_share"] = show["anomaly_share"].map("{:.0%}".format)
    print(show.to_string(index=False))

    print("\n  FAULT-CODE LEAD TIMES (precursor -> line stop)")
    print("  " + "-" * 80)
    if res.lead_times.empty:
        print("   no precursor signal found")
    else:
        lt = res.lead_times[["precursor_code", "occurrences", "precision",
                             "recall", "median_lead_min", "lift"]].copy()
        lt["precision"] = lt["precision"].map("{:.1%}".format)
        lt["recall"] = lt["recall"].map("{:.1%}".format)
        lt["median_lead_min"] = lt["median_lead_min"].map("{:.0f}".format)
        lt["lift"] = lt["lift"].map("{:.2f}".format)
        print(lt.head(8).to_string(index=False))
