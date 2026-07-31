"""End-to-end verification.

Runs the whole system and asserts the things that would be embarrassing to get
wrong in front of someone: numbers that contradict each other, metrics that
overclaim, tools that crash, a copilot that answers questions it shouldn't.

    python verify.py

Exits non-zero on failure, so it can gate a deploy.
"""

from __future__ import annotations

import sys
import traceback
import warnings
from pathlib import Path

# Escalate deprecation warnings to errors.
#
# The learning loop shipped a crash that only fired on newer pandas:
# np.array_split on a DataFrame used DataFrame.swapaxes, which pandas
# deprecated and then removed. On the development machine it printed a
# FutureWarning and carried on; on a machine with a newer pandas it returned
# bare numpy arrays and the tab died. The warning was visible the whole time
# and was being filtered out of test output as noise.
#
# A deprecation warning is a scheduled outage on somebody else's calendar.
# Treating it as an error here means that outage lands during verification
# rather than during a demo.
warnings.simplefilter("error", FutureWarning)
warnings.simplefilter("error", DeprecationWarning)

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

PASS, FAIL, WARN = "PASS", "FAIL", "WARN"
results: list[tuple[str, str, str]] = []


def check(name: str, condition: bool, detail: str = "", warn_only: bool = False) -> None:
    status = PASS if condition else (WARN if warn_only else FAIL)
    results.append((status, name, detail))


def main() -> int:
    from agents.copilot import CopilotAgent
    from core.db import build_database, get_fault_events, get_lines, get_meta, get_telemetry
    from core.orchestrator import Orchestrator
    from core.profile import load_profile
    from core.tools import TOOL_SCHEMAS, PlantTools

    db = sys.argv[1] if len(sys.argv) > 1 else str(PROJECT_ROOT / "data" / "plant.db")

    print("=" * 78)
    print("VERIFICATION")
    print("=" * 78)

    # ---- profile ----------------------------------------------------
    profile = load_profile()
    check("Profile loads", profile is not None)
    check("Profile has failure modes", len(profile.failure_modes) >= 4,
          f"{len(profile.failure_modes)} modes")
    check("Every failure mode has SAP codes",
          all(m.sap.get("damage_code") and m.sap.get("cause_code") for m in profile.failure_modes))
    check("Hierarchy produces lines", profile.line_count == 12, f"{profile.line_count} lines")

    # ---- database ---------------------------------------------------
    if not Path(db).exists():
        build_database(db_path=db)
    telemetry = get_telemetry(db_path=db)
    faults = get_fault_events(db_path=db)
    lines = get_lines(db_path=db)
    meta = get_meta(db_path=db)

    check("Telemetry loaded", len(telemetry) > 1000, f"{len(telemetry):,} rows")
    check("Fault events loaded", len(faults) > 100, f"{len(faults):,} events")
    check("Lines loaded", len(lines) == 12, f"{len(lines)} lines")
    check("Provenance recorded", bool(meta.get("provenance")), meta.get("provenance", "")[:50])
    check("No leakage: mode flags excluded from features",
          all(m.id.lower() not in profile.feature_columns for m in profile.failure_modes))

    real_faults = faults[faults["is_nuisance"] == 0]
    check("Real faults present", len(real_faults) > 50, f"{len(real_faults)} real")
    actionable = len(real_faults) / max(len(faults), 1)
    check("Actionable alert share is realistic (1-10%)", 0.01 <= actionable <= 0.10,
          f"{actionable:.1%} (industry ~3%)")

    # ---- pipeline ---------------------------------------------------
    result = Orchestrator(profile).run(telemetry, faults, lines)
    check("Pipeline completes", result.ok)
    check("All agents ran", len(result.runs) == 5, f"{len(result.runs)} agents")
    check("Data quality passed", result.quality.can_proceed, result.quality.verdict.value)

    m = result.models.metrics
    check("Recall is high", m.recall >= 0.80, f"recall {m.recall:.3f}")
    check("PR-AUC beats the base rate", m.pr_auc > m.positive_rate * 3,
          f"PR-AUC {m.pr_auc:.3f} vs base rate {m.positive_rate:.3f}")
    check("Model is not perfect (would indicate leakage)",
          m.pr_auc < 0.999 and m.precision < 0.999,
          f"PR-AUC {m.pr_auc:.3f}, precision {m.precision:.3f}", warn_only=True)
    check("Threshold is cost-tuned, not 0.5", abs(result.prediction.threshold - 0.5) > 0.05,
          f"threshold {result.prediction.threshold:.3f}")

    # ---- consistency: the load-bearing check ------------------------
    tools = PlantTools(result, profile)
    kpis = tools.get_fleet_kpis()
    check("Tool KPIs match diagnostics",
          kpis["lines"] == result.diagnostics.fleet.lines
          and kpis["alerts_total"] == result.diagnostics.fleet.fault_events,
          "chart and copilot read the same source")

    risks = tools.get_top_risks(3)
    top_from_tool = risks["lines"][0]["func_loc"]
    top_from_frame = result.prediction.by_line.iloc[0]["func_loc"]
    check("Tool ranking matches the chart ranking", top_from_tool == top_from_frame,
          f"{top_from_tool}")

    tool_prob = risks["lines"][0]["failure_probability_pct"]
    frame_prob = round(float(result.prediction.by_line.iloc[0]["failure_probability"]) * 100, 1)
    check("Tool probability matches the chart probability", abs(tool_prob - frame_prob) < 0.05,
          f"{tool_prob}% vs {frame_prob}%")

    perf = tools.get_model_performance()
    check("Reported recall matches the model", abs(perf["recall"] - round(m.recall, 3)) < 1e-6)
    check("Accuracy is never reported", "accuracy" not in {k.lower() for k in perf},
          "deliberately absent from the metrics surface")

    # ---- lead-time honesty ------------------------------------------
    lt = result.prediction.lead_times
    if not lt.empty:
        sig = lt[lt["is_significant"]]
        check("Some precursors are rejected", len(sig) < len(lt),
              f"{len(sig)} of {len(lt)} significant")
        check("Significant precursors clear the base rate",
              bool((sig["lift"] > 1.2).all()) if len(sig) else True,
              f"min lift {sig['lift'].min():.2f}" if len(sig) else "none")

    # ---- planner ----------------------------------------------------
    if result.planner and result.planner.notifications:
        for n in result.planner.notifications:
            check(f"Notification {n.functional_location} is coherent",
                  (n.net_benefit > 0) == ("Act now" in n.recommendation),
                  f"net ${n.net_benefit:,.0f} / {n.recommendation[:20]}")
            check(f"Notification {n.functional_location} has SAP codes",
                  bool(n.damage_code and n.cause_code and n.notification_type))

        curve = result.planner.budget_curve
        if not curve.empty:
            opt = float(curve.loc[curve["expected_cost"].idxmin(), "threshold"])
            check("Budget curve optimum agrees with the model threshold",
                  abs(opt - result.prediction.threshold) < 0.15,
                  f"curve {opt:.3f} vs model {result.prediction.threshold:.3f}")

    # ---- tools ------------------------------------------------------
    import json

    failed_tools = []
    for schema in TOOL_SCHEMAS:
        fn = getattr(tools, schema["name"], None)
        if fn is None:
            failed_tools.append(schema["name"])
            continue
        try:
            args = {}
            if "func_loc" in schema.get("parameters", {}).get("properties", {}):
                args["func_loc"] = "L04"
            json.dumps(fn(**args))
        except Exception as exc:
            failed_tools.append(f"{schema['name']}: {exc}")
    check("Every declared tool is callable and JSON-safe", not failed_tools,
          "; ".join(failed_tools) or f"{len(TOOL_SCHEMAS)} tools")

    # ---- copilot ----------------------------------------------------
    copilot = CopilotAgent(tools)
    a = copilot.ask("Which line needs attention first?")
    check("Copilot answers in-scope questions", len(a.text) > 40 and not a.declined,
          f"mode={a.mode}")
    check("Copilot cites the same top line", top_from_tool.split("-")[-1] in a.text,
          top_from_tool)

    d = copilot.ask("What was our revenue last quarter?")
    check("Copilot declines out-of-scope questions", d.declined, "revenue question refused")

    d2 = copilot.ask("Who should we hire for the maintenance team?")
    check("Copilot declines HR questions", d2.declined)

    # ---- learning loop ----------------------------------------------
    from learning.drift import detect_drift
    from learning.loop import FeedbackStore, run_replay

    store = FeedbackStore("/tmp/_verify_feedback.db")
    registry, cycles = run_replay(telemetry, profile, profile.cost_model, store, n_cycles=4)
    check("Learning loop runs", len(cycles) >= 4, f"{len(cycles)} cycles")
    check("Multiple model versions trained", len(registry.versions) >= 3,
          f"{len(registry.versions)} versions")
    rejected = sum(1 for v in registry.versions if not v.promoted)
    check("Champion-challenger rejects some challengers", rejected >= 1,
          f"{rejected} rejected", warn_only=True)

    counts = store.counts()
    check("Feedback contains both verdicts",
          counts["confirmed"] > 0 and counts["false_alarm"] > 0,
          f"{counts['confirmed']} confirmed / {counts['false_alarm']} false")
    check("Feedback is not degenerate (>10% of each)",
          min(counts["confirmed"], counts["false_alarm"]) / max(counts["total"], 1) > 0.10,
          "a lopsided split means the signal is broken")

    final = cycles[-1]
    check("Learning improves or holds recall", final.recall >= cycles[0].recall - 0.01,
          f"{cycles[0].recall:.3f} -> {final.recall:.3f}")

    # ---- charts -----------------------------------------------------
    from viz import charts

    p, dg, pl = result.prediction, result.diagnostics, result.planner
    loc = p.by_line.iloc[0]["func_loc"]
    chart_checks = {
        "fleet_risk_bar": lambda: charts.fleet_risk_bar(p.by_line, profile, p.threshold),
        "plant_comparison": lambda: charts.plant_comparison(dg.by_plant),
        "risk_distribution": lambda: charts.risk_distribution(p.by_line, profile),
        "sensor_trend": lambda: charts.sensor_trend(telemetry, p.scored, profile, loc),
        "tool_life_gauge": lambda: charts.tool_life_gauge(174, profile),
        "fault_timeline": lambda: charts.fault_timeline(faults, loc, profile),
        "fault_pareto": lambda: charts.fault_pareto(dg.pareto),
        "lead_time_chart": lambda: charts.lead_time_chart(p.lead_times),
        "alert_budget": lambda: charts.alert_budget(pl.budget_curve, p.threshold),
        "driver_bars": lambda: charts.driver_bars(result.causes[loc].drivers, profile),
        "cost_waterfall": lambda: charts.cost_waterfall(pl.notifications),
        "learning_history": lambda: charts.learning_history(
            pd.DataFrame([{"Cycle": c.cycle, "Recall": c.recall, "Precision": c.precision,
                           "Promoted": "yes" if c.promoted else "no",
                           "Confirmed": c.feedback_confirmed,
                           "False alarms": c.feedback_false_alarm,
                           "Max PSI": c.drift_psi} for c in cycles])
        ),
    }
    broken = []
    for name, fn in chart_checks.items():
        try:
            fn()
        except Exception as exc:
            broken.append(f"{name}: {exc}")
    check("Every chart renders", not broken, "; ".join(broken) or f"{len(chart_checks)} charts")

    # ---- universal: genuinely different machine types ----------------
    from agents.profiler import ProfilerAgent
    from core.profile import profile_from_dict

    rng = np.random.default_rng(7)
    nn = 1500
    volt = rng.normal(170, 15, nn)
    vib = rng.normal(40, 5, nn)
    oil = rng.normal(65, 8, nn)
    p1 = rng.normal(50, 10, nn)

    machine_cases = {
        "industrial (Azure-style)": (
            pd.DataFrame({
                "datetime": pd.date_range("2026-01-01", periods=nn, freq="h").astype(str),
                "machineID": rng.integers(1, 12, nn), "volt": volt,
                "rotate": rng.normal(450, 50, nn), "pressure": rng.normal(100, 11, nn),
                "vibration": vib, "failure": ((volt > 196) | (vib > 50)).astype(int),
            }), "machineid", True),
        "air compressor (MetroPT-style)": (
            pd.DataFrame({
                "timestamp": pd.date_range("2026-01-01", periods=nn, freq="min").astype(str),
                "TP2": rng.normal(1, 0.5, nn), "TP3": rng.normal(9, 0.5, nn),
                "Oil_temperature": oil, "Motor_current": rng.normal(4, 2, nn),
                "COMP": (oil > 80).astype(int),
            }), None, True),
        "pump (text label)": (
            pd.DataFrame({
                "timestamp": pd.date_range("2026-01-01", periods=nn, freq="min").astype(str),
                "sensor_00": p1, "sensor_01": rng.normal(50, 10, nn),
                "sensor_02": rng.normal(50, 10, nn),
                "machine_status": np.where(p1 > 72, "BROKEN", "NORMAL"),
            }), None, True),
        "unlabelled turbine": (
            pd.DataFrame({
                "ts": pd.date_range("2026-01-01", periods=nn, freq="10min").astype(str),
                "turbine_id": rng.integers(1, 7, nn),
                "wind_speed_ms": rng.gamma(4, 2, nn), "rotor_rpm": rng.normal(15, 3, nn),
                "gearbox_oil_temp_c": rng.normal(58, 6, nn),
                "power_output_kw": rng.normal(1800, 400, nn),
            }), "turbine_id", False),
    }

    for case_name, (frame, ent, expect_supervised) in machine_cases.items():
        try:
            pres = ProfilerAgent().run(frame, case_name)
            gprof = profile_from_dict(pres.profile_dict)
            slugs = {c.name: c.slug for c in pres.dataset.columns}
            mapped = frame.rename(columns=slugs)
            lab = pres.dataset.label
            if lab is not None:
                col = mapped[slugs.get(lab.name, lab.name)]
                num = pd.to_numeric(col, errors="coerce")
                mapped["failure"] = (
                    (num.fillna(0) > 0).astype(int) if num.notna().all()
                    else (col.astype(str) == col.astype(str).value_counts().idxmin()).astype(int)
                )
            else:
                mapped["failure"] = 0
            tcol = pres.dataset.timestamp
            if tcol is not None and tcol.slug in mapped.columns:
                mapped["ts"] = mapped[tcol.slug].astype(str)

            gdb = f"/tmp/_verify_{abs(hash(case_name)) % 9999}.db"
            build_database(mapped=mapped, db_path=gdb, profile=gprof,
                           entity_column=slugs.get(ent, ent) if ent else None)
            gres = Orchestrator(gprof).run(
                get_telemetry(db_path=gdb), get_fault_events(db_path=gdb), get_lines(db_path=gdb)
            )
            check(f"Universal: {case_name} completes", gres.ok)
            check(f"Universal: {case_name} supervised as expected",
                  (gres.models.failure_clf is not None) == expect_supervised)
            gtools = PlantTools(gres, gprof)
            ans = CopilotAgent(gtools).ask("Which unit needs attention first?")
            check(f"Universal: {case_name} copilot answers", len(ans.text) > 30)
        except Exception as exc:
            check(f"Universal: {case_name} completes", False, f"{type(exc).__name__}: {exc}")

    # A model with no predictive power must refuse to prescribe maintenance.
    noise = pd.DataFrame({
        "machineID": rng.integers(1, 10, nn),
        "a": rng.normal(0, 1, nn), "b": rng.normal(0, 1, nn), "c": rng.normal(0, 1, nn),
        "failure": (rng.random(nn) < 0.06).astype(int),
    })
    npres = ProfilerAgent().run(noise, "pure noise")
    nprof = profile_from_dict(npres.profile_dict)
    nmap = noise.rename(columns={c.name: c.slug for c in npres.dataset.columns})
    nmap["failure"] = noise["failure"]
    build_database(mapped=nmap, db_path="/tmp/_verify_noise.db", profile=nprof,
                   entity_column="machineid")
    nres = Orchestrator(nprof).run(
        get_telemetry(db_path="/tmp/_verify_noise.db"),
        get_fault_events(db_path="/tmp/_verify_noise.db"),
        get_lines(db_path="/tmp/_verify_noise.db"),
    )
    check("Signal-free model is detected", not nres.models.metrics.has_signal,
          f"lift {nres.models.metrics.lift_over_base:.2f}x")
    check("Signal-free model raises NO notifications",
          len(nres.planner.notifications) == 0,
          "prescribing from noise would be the worst possible failure")
    # SHAP happily explains a model fitted to noise, and the output looks
    # exactly as confident as a real explanation. If the planner refuses to
    # prescribe but the Root Cause tab still names drivers, the two disagree --
    # and a reviewer will notice.
    _ncause = next(iter(nres.causes.values()))
    check("Signal-free model shows NO attribution",
          len(_ncause.drivers) == 0,
          "explaining noise attaches false authority to it")
    check("Signal-free attribution says why it is withheld",
          "no predictive power" in _ncause.caveat.lower())

    # ---- charts must survive empty inputs ---------------------------
    from agents.diagnostics import DiagnosticsAgent, PARETO_COLUMNS
    # An empty result is an ordinary outcome -- a plant with no faults, a file
    # with no labels. Charting code that assumes rows turns "nothing happened"
    # into a red traceback, which reads as a broken product.
    import pandas as _pd
    _empty_cases = [
        ("fault_pareto", lambda: charts.fault_pareto(_pd.DataFrame())),
        ("fleet_risk_bar", lambda: charts.fleet_risk_bar(_pd.DataFrame(), profile, 0.5)),
        ("risk_distribution", lambda: charts.risk_distribution(_pd.DataFrame(), profile)),
        ("plant_comparison", lambda: charts.plant_comparison(_pd.DataFrame())),
        ("lead_time_chart", lambda: charts.lead_time_chart(_pd.DataFrame())),
        ("alert_budget", lambda: charts.alert_budget(_pd.DataFrame(), 0.5)),
        ("cost_waterfall", lambda: charts.cost_waterfall([])),
        ("driver_bars", lambda: charts.driver_bars([], profile)),
    ]
    _crashed = []
    for _name, _fn in _empty_cases:
        try:
            _fn()
        except Exception as _e:
            _crashed.append(f"{_name}: {type(_e).__name__}")
    check("Every chart renders on empty input", not _crashed,
          "; ".join(_crashed) or f"{len(_empty_cases)} charts")

    check("Empty pareto still carries its columns",
          list(DiagnosticsAgent(profile).fault_pareto(_pd.DataFrame()).columns) == PARETO_COLUMNS,
          "callers read df['is_nuisance'] without checking emptiness first")

    # ---- fault injection must actually move the analytics ------------
    # A stress-test control that changes nothing is worse than none: it invites
    # exactly the "is this hardcoded?" question it exists to answer.
    from core.inject import inject as _inject, injectable_sensors as _isens

    _sens = _isens(telemetry, profile)
    _derived = {f["name"] for f in getattr(profile, "derived_features", [])}
    check("Injection offers real input sensors only",
          _sens and not (set(_sens) & _derived) and not any(
              c.lower().endswith("_id") or c.lower() in {"obs_id", "index", "udi"}
              for c in _sens),
          f"{len(_sens)} channels, no derived features or row ids")

    _bl = result.prediction.by_line.set_index("func_loc")
    _victim = _bl["failure_probability"].idxmin()
    _base_share = float(_bl.loc[_victim, "anomaly_share"])

    # Not every sensor raises the anomaly rate -- some shifts move a machine
    # INTO a denser region of the data. The honest claim is that degrading a
    # driving sensor is detected, and that the response scales with severity.
    _best, _best_shares = None, None
    for _s in _sens:
        _shares = []
        for _sev in ("mild", "moderate", "severe"):
            _inj = _inject(telemetry, _victim, _s, mode="drift",
                           severity=_sev, profile_for_features=profile)
            _r = Orchestrator(profile).run(_inj.telemetry, faults, lines)
            _shares.append(float(_r.prediction.by_line.set_index(
                "func_loc").loc[_victim, "anomaly_share"]))
        if _best_shares is None or _shares[-1] > _best_shares[-1]:
            _best, _best_shares = _s, _shares

    check("Injection raises the anomaly rate",
          _best_shares[-1] > _base_share,
          f"{_best}: {_base_share:.1%} -> {_best_shares[-1]:.1%}")
    # Monotonic for the anomaly detector, which measures distance from normal.
    # Deliberately NOT asserted for the supervised score: tree models saturate
    # outside their training range, and encoding a false expectation here would
    # make the suite lie about a real property of the model.
    check("Anomaly response scales with severity",
          all(_best_shares[i] <= _best_shares[i + 1] for i in range(len(_best_shares) - 1)),
          " -> ".join(f"{v:.1%}" for v in _best_shares))

    _labelled = _inject(telemetry, _victim, _sens[0], mode="drift",
                        severity="moderate", profile_for_features=profile)
    check("Injection never alters the failure label",
          _labelled.telemetry["failure"].equals(telemetry["failure"]),
          "changing labels would make the demonstration circular")
    check("Injection result is disclosed as simulated",
          "SIMULATED" in _labelled.disclosure and "not retrained" in _labelled.disclosure)

    # ---- the learning loop on an INFERRED profile --------------------
    # The suite ran the loop only against the built-in preset, so a crash that
    # needed an auto-profiled upload to reach it went unnoticed. That is the
    # path a real user takes.
    from agents.profiler import ProfilerAgent as _PA
    from core.profile import profile_from_dict as _pfd
    from core.schema import profile_dataset as _pds
    from learning.loop import FeedbackStore as _FS, run_replay as _rr

    _rng = np.random.default_rng(77)
    _n = 3000
    _raw = pd.DataFrame({
        "reading_time": pd.date_range("2026-01-01", periods=_n, freq="10min").astype(str),
        "asset": _rng.choice([f"A{i}" for i in range(1, 6)], _n),
        "p1": _rng.normal(9, 1.4, _n).round(3),
        "p2": _rng.normal(70, 8, _n).round(3),
        "p3": _rng.normal(410, 45, _n).round(3),
    })
    _haz = 0.9 * (_raw.p1 - 9) / 1.4 + 0.9 * (_raw.p2 - 70) / 8
    _raw["stopped"] = (_rng.random(_n) < 1 / (1 + np.exp(-(_haz - 2.9)))).astype(int)

    _ds = _pds(_raw)
    _prof = _pfd(_PA().run(_raw, "inferred.csv").profile_dict)
    _slugs = {c.name: c.slug for c in _ds.columns}
    _m = _raw.rename(columns=_slugs)
    _m["failure"] = _raw["stopped"].astype(int)
    _m["ts"] = _raw["reading_time"].astype(str)
    build_database(mapped=_m, db_path="/tmp/_verify_inferred.db", profile=_prof,
                   entity_column=_slugs.get("asset"), provenance_override="verify")
    _tel = get_telemetry(db_path="/tmp/_verify_inferred.db")

    try:
        _store = _FS(Path("/tmp/_verify_inferred_fb.db"))
        _store.clear()
        _reg, _res = _rr(_tel, _prof, _prof.cost_model, _store, n_cycles=6)
        check("Learning loop runs on an inferred profile", len(_res) >= 6,
              f"{len(_res)} cycles")
    except Exception as _e:
        check("Learning loop runs on an inferred profile", False,
              f"{type(_e).__name__}: {_e}")

    # ---- copilot must never leak placeholder values ------------------
    # "predicted mode None, implicating the None" shipped to the user for
    # every inferred profile. Absent information must read as absence.
    from agents.copilot import CopilotAgent as _CA
    from core.tools import PlantTools as _PT
    _cp = _CA(_PT(result, profile))
    _answers = {q: _cp.ask(q).text for q in (
        "which machine needs attention first?",
        "why is the top machine at risk?",
        "show me anomalies",
    )}
    # Word boundaries matter: a bare substring test flags "nan" inside
    # "maintenance" and reports a leak that is not there. A check that cries
    # wolf gets switched off, which is worse than not having it.
    import re as _re
    _placeholder = _re.compile(r"\b(None|nan|NaN|UNCL|UNCLASSIFIED-FAILURE)\b")
    _leaks = [q for q, a in _answers.items() if _placeholder.search(a)]
    check("Copilot never prints placeholder values", not _leaks,
          f"leaked in: {_leaks}" if _leaks else "no None/nan/UNCL in prose")

    # A "why" question with no unit named must still explain something, and an
    # anomaly question must reach the anomaly tool rather than the generic
    # overview -- answering a different question is worse than declining.
    check("Copilot routes 'why' to an explanation",
          "explain_line" in _cp.ask("why is the top machine at risk?").tools_used)
    check("Copilot routes anomaly questions to the anomaly tool",
          "get_anomalies" in _cp.ask("show me anomalies").tools_used)

    # ---- disclosure -------------------------------------------------
    check("Data disclosure is present", len(profile.disclosure) > 40)
    check("Root cause carries the causation caveat",
          "causation" in result.causes[loc].caveat.lower())

    # ---- report -----------------------------------------------------
    print()
    n_pass = sum(1 for s, _, _ in results if s == PASS)
    n_warn = sum(1 for s, _, _ in results if s == WARN)
    n_fail = sum(1 for s, _, _ in results if s == FAIL)

    for status, name, detail in results:
        if status == PASS:
            continue
        print(f"  [{status}] {name}")
        if detail:
            print(f"         {detail}")

    if n_fail == 0 and n_warn == 0:
        print("  (all checks passed)")

    print()
    print("=" * 78)
    print(f"  {n_pass} passed · {n_warn} warnings · {n_fail} failures")
    print("=" * 78)

    if n_fail:
        print("\n  FAILURES:")
        for status, name, detail in results:
            if status == FAIL:
                print(f"    - {name}: {detail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(2)
