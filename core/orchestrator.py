"""Orchestrator.

Sequences the agent pipeline and reports progress as it goes.

The ordering is not arbitrary. Data Quality runs first and can halt everything:
scoring data that failed validation produces plausible-looking numbers that are
wrong, which is worse than producing nothing. Each later agent depends on the
output of the ones before it.

    Data Quality -> Diagnostics -> Prediction -> Root Cause -> Maintenance Planner

Progress is emitted through a callback so the UI can show the agents working
one by one. That visibility is deliberate -- it communicates the architecture
without needing a slide.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable

import pandas as pd

from agents.data_quality import DataQualityAgent, QualityReport, Verdict
from agents.diagnostics import DiagnosticsAgent, DiagnosticsResult
from agents.planner import MaintenancePlannerAgent, PlannerResult
from agents.prediction import PredictionAgent, PredictionResult
from agents.root_cause import RootCause, RootCauseAgent
from core.model import TrainedModels, train
from core.profile import MachineProfile

ProgressCallback = Callable[[str, str, str], None]  # (agent, status, detail)


@dataclass
class AgentRun:
    """One agent's execution record."""

    name: str
    status: str          # running | done | skipped | failed
    detail: str = ""
    duration_s: float = 0.0


@dataclass
class AnalysisResult:
    """Everything the pipeline produced. The UI and the copilot both read this,
    so the dashboard and the chat can never disagree."""

    quality: QualityReport | None = None
    diagnostics: DiagnosticsResult | None = None
    prediction: PredictionResult | None = None
    causes: dict[str, RootCause] = field(default_factory=dict)
    planner: PlannerResult | None = None
    models: TrainedModels | None = None
    runs: list[AgentRun] = field(default_factory=list)
    halted: bool = False
    halt_reason: str = ""

    @property
    def ok(self) -> bool:
        return not self.halted and self.prediction is not None

    def all_headlines(self) -> list[str]:
        out: list[str] = []
        if self.diagnostics:
            out += self.diagnostics.headlines
        if self.prediction:
            out += self.prediction.headlines
        if self.planner:
            out += self.planner.headlines
        return out


class Orchestrator:
    """Runs the agent pipeline."""

    def __init__(
        self,
        profile: MachineProfile,
        models: TrainedModels | None = None,
        cost_model: dict[str, Any] | None = None,
    ):
        self.profile = profile
        self.models = models
        self.cost_model = cost_model or dict(profile.cost_model)

    def run(
        self,
        telemetry: pd.DataFrame,
        faults: pd.DataFrame,
        lines: pd.DataFrame,
        on_progress: ProgressCallback | None = None,
        train_if_needed: bool = True,
    ) -> AnalysisResult:
        result = AnalysisResult()

        def emit(agent: str, status: str, detail: str = "") -> None:
            if on_progress:
                on_progress(agent, status, detail)

        # --- 1. Data Quality -- has veto power -------------------------
        started = time.perf_counter()
        emit("Data Quality", "running", "validating input")
        quality = DataQualityAgent(self.profile).run(telemetry)
        result.quality = quality
        elapsed = time.perf_counter() - started

        counts = quality.counts
        detail = f"{counts['pass']} passed, {counts['warn']} warnings, {counts['fail']} failures"

        if not quality.can_proceed:
            result.runs.append(AgentRun("Data Quality", "failed", detail, elapsed))
            result.halted = True
            result.halt_reason = "; ".join(c.detail for c in quality.failures())
            emit("Data Quality", "failed", detail)
            for name in ("Diagnostics", "Prediction", "Root Cause", "Maintenance Planner"):
                result.runs.append(AgentRun(name, "skipped", "blocked by data quality"))
                emit(name, "skipped", "blocked by data quality")
            return result

        result.runs.append(AgentRun("Data Quality", "done", detail, elapsed))
        emit("Data Quality", "done", detail)

        # --- 2. Diagnostics -------------------------------------------
        started = time.perf_counter()
        emit("Diagnostics", "running", "computing KPIs and fault analytics")
        diagnostics = DiagnosticsAgent(self.profile).run(telemetry, faults, lines)
        result.diagnostics = diagnostics
        elapsed = time.perf_counter() - started
        detail = (
            f"{diagnostics.fleet.lines} lines, {diagnostics.fleet.fault_events:,} alerts, "
            f"{diagnostics.fleet.actionable_share:.1%} actionable"
        )
        result.runs.append(AgentRun("Diagnostics", "done", detail, elapsed))
        emit("Diagnostics", "done", detail)

        # --- 3. Prediction (trains on first run) -----------------------
        started = time.perf_counter()
        if self.models is None:
            if not train_if_needed:
                result.halted = True
                result.halt_reason = "No trained model available."
                return result
            emit("Prediction", "running", "training models")
            self.models = train(
                telemetry,
                self.profile,
                span_hours=diagnostics.fleet.span_hours,
                cost_model=self.cost_model,
            )
        emit("Prediction", "running", "scoring fleet")
        prediction = PredictionAgent(self.profile, self.models).run(telemetry, faults, lines)
        result.prediction = prediction
        result.models = self.models
        elapsed = time.perf_counter() - started
        n_alerting = int(prediction.by_line["alerting"].sum())
        detail = (
            f"{n_alerting} line(s) above threshold {self.models.threshold:.3f}; "
            f"recall {self.models.metrics.recall:.2f}"
        )
        result.runs.append(AgentRun("Prediction", "done", detail, elapsed))
        emit("Prediction", "done", detail)

        # --- 4. Root Cause --------------------------------------------
        started = time.perf_counter()
        emit("Root Cause", "running", "attributing drivers")
        causes = RootCauseAgent(self.profile, self.models).run(telemetry, prediction.by_line)
        result.causes = causes
        elapsed = time.perf_counter() - started
        detail = f"{len(causes)} line(s) explained"
        result.runs.append(AgentRun("Root Cause", "done", detail, elapsed))
        emit("Root Cause", "done", detail)

        # --- 5. Maintenance Planner -----------------------------------
        started = time.perf_counter()
        emit("Maintenance Planner", "running", "drafting notifications")
        scored = prediction.scored
        if "failure" in telemetry.columns and "failure" not in scored.columns:
            scored = scored.merge(
                telemetry[["ts", "func_loc", "failure"]], on=["ts", "func_loc"], how="left"
            )
        planner = MaintenancePlannerAgent(self.profile, self.models, self.cost_model).run(
            prediction.by_line, causes, scored, span_hours=diagnostics.fleet.span_hours
        )
        result.planner = planner
        elapsed = time.perf_counter() - started
        detail = f"{len(planner.notifications)} SAP PM notification(s) drafted"
        result.runs.append(AgentRun("Maintenance Planner", "done", detail, elapsed))
        emit("Maintenance Planner", "done", detail)

        return result


if __name__ == "__main__":
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_fault_events, get_lines, get_telemetry
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()

    def show(agent: str, status: str, detail: str) -> None:
        marker = {"running": "  ...", "done": "  [OK]", "skipped": "  [--]", "failed": "  [XX]"}[status]
        if status != "running":
            print(f"{marker} {agent:<22} {detail}")

    print("=" * 76)
    print("ORCHESTRATOR")
    print("=" * 76)
    res = Orchestrator(prof).run(
        get_telemetry(db_path=db), get_fault_events(db_path=db), get_lines(db_path=db),
        on_progress=show,
    )

    print("\n  TIMINGS")
    for r in res.runs:
        print(f"    {r.name:<22} {r.status:<8} {r.duration_s:6.2f}s")

    print("\n  HEADLINES")
    for h in res.all_headlines():
        print(f"    - {h}")

    print(f"\n  pipeline ok: {res.ok}")
