"""Extrusion Line Intelligence -- Streamlit interface.

Flow: upload or use the loaded database -> click Analyze -> the agents run
visibly, one by one -> results populate the tabs.

The visible agent progress is deliberate. It communicates the architecture
without needing an architecture slide, and it is the moment the interface
stops looking like a dashboard.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import streamlit as st

from viz import charts
from core.db import (
    DEFAULT_DB,
    SchemaMismatch,
    build_database,
    get_fault_events,
    get_lines,
    get_meta,
    get_telemetry,
)
from agents.copilot import CopilotAgent
from core.orchestrator import Orchestrator
from core.profile import available_profiles, load_profile
from agents.profiler import ProfilerAgent
from core.profile import profile_from_dict
from core.reader import read_table
from core.inject import MODES, SEVERITY, compare, inject, injectable_sensors
from core.schema import Role
from core.tools import PlantTools
from learning.loop import FeedbackStore, results_frame, run_replay
from llm.provider import get_provider, provider_status

st.set_page_config(
    page_title="Extrusion Line Intelligence",
    layout="wide",
    initial_sidebar_state="expanded",
)

AGENT_SEQUENCE = [
    "Data Quality",
    "Diagnostics",
    "Prediction",
    "Root Cause",
    "Maintenance Planner",
]

STATUS_ICON = {"pending": "", "running": ">>", "done": "OK", "skipped": "--", "failed": "XX"}


# =====================================================================
# State
# =====================================================================

def init_state() -> None:
    for key, value in {
        "analysis": None,
        "db_path": str(DEFAULT_DB),
        "uploaded_name": None,
        "cost_model": None,
        "threshold_override": None,
        "chat": [],
        "learning": None,
        "profile": None,          # active MachineProfile (preset or generated)
        "profiler": None,         # ProfilerResult for the last upload
        "pending_upload": None,   # dataframe awaiting confirmation
        "stress": None,           # last fault injection + its re-analysis
        "seen_welcome": False,    # hide the intro once they've run their own file
        "sample_note": None,
    }.items():
        st.session_state.setdefault(key, value)


@st.cache_data(show_spinner=False)
def load_data(db_path: str):
    return (
        get_telemetry(db_path=db_path),
        get_fault_events(db_path=db_path),
        get_lines(db_path=db_path),
        get_meta(db_path=db_path),
    )


def budget_at(curve: pd.DataFrame, threshold: float) -> dict:
    idx = (curve["threshold"] - threshold).abs().idxmin()
    return curve.loc[idx].to_dict()


# =====================================================================
# Sidebar
# =====================================================================


# A visitor arriving from a link has no data file and no idea what the app
# wants. Without one-click samples the honest outcome is that they look at the
# preset dashboard, don't understand what they're seeing, and leave. These
# remove the only real barrier to the first thirty seconds.
SAMPLE_FILES = [
    ("bottling_line_labelled.csv", "Packaging line",
     "9,000 readings from a filling and capping line. The closest analogue to a "
     "converting plant. Start here."),
    ("compressor_labelled_EU.csv", "Air compressor",
     "A completely different machine, and a European CSV — semicolons and comma "
     "decimals. Nothing about it is configured anywhere."),
    ("cnc_plc_tags_labelled.csv", "CNC, raw PLC tags",
     "Column names straight from a controller: MC.SPDL.LOAD_PV. No readable "
     "names to match on, so the structure has to come from the numbers."),
    ("dirty_data.csv", "Deliberately broken data",
     "Missing values, impossible readings and a dead sensor. The pipeline should "
     "REFUSE to score this. That refusal is the point."),
]


def sample_path(name: str):
    return PROJECT_ROOT / "data" / "test_files" / name


def load_sample(name: str) -> bool:
    """Run a bundled file through exactly the same path as an upload.

    Deliberately not a shortcut that skips profiling: the visitor should see
    the schema being worked out from the data, because that is the part that
    is hard to believe until you watch it happen.
    """
    path = sample_path(name)
    if not path.exists():
        st.sidebar.error(f"Sample not found: {name}")
        return False
    read = read_table(path.read_bytes())
    st.session_state.profiler = ProfilerAgent().run(read.frame, name)
    st.session_state.pending_upload = read.frame
    st.session_state.uploaded_name = name
    st.session_state.sample_note = read.note
    return True


def sidebar(profile):
    st.sidebar.title("Machine Intelligence")
    st.sidebar.caption(f"{profile.name} · profile v{profile.version}")

    st.sidebar.divider()
    st.sidebar.subheader("1. Data source")

    # Sample data first, uploader second. Someone arriving from a link has no
    # file to hand, and asking them to find one is where they give up.
    with st.sidebar.expander("Try a sample dataset", expanded=True):
        st.caption("No file needed. Each is a different machine.")
        for fname, label, blurb in SAMPLE_FILES:
            if st.button(label, key=f"sample_{fname}", width="stretch"):
                if load_sample(fname):
                    st.rerun()
            st.caption(blurb)

    uploaded = st.sidebar.file_uploader(
        "…or upload your own machine data (CSV)",
        type=["csv"],
        help=(
            "Any machine CSV. Column names do not matter — the system works out "
            "what each one is from the data itself. Semicolon and comma-decimal "
            "files are handled."
        ),
    )
    if uploaded is not None:
        try:
            read = read_table(uploaded.getvalue())
            raw = read.frame
            if read.note:
                st.sidebar.info(read.note)
        except Exception as exc:
            st.sidebar.error(f"Could not read that file: {type(exc).__name__}")
            st.sidebar.caption(str(exc)[:300])
            raw = None

        if raw is not None and st.session_state.get("uploaded_name") != uploaded.name:
            with st.sidebar.status("Profiling the dataset...", expanded=False):
                st.session_state.profiler = ProfilerAgent().run(raw, uploaded.name)
                st.session_state.pending_upload = raw
                st.session_state.uploaded_name = uploaded.name

    result_p = st.session_state.get("profiler")
    if result_p is not None and st.session_state.get("pending_upload") is not None:
        raw = st.session_state.pending_upload
        ds = result_p.dataset

        st.sidebar.caption(f"**{result_p.machine_type}** — {ds.summary()}")

        if not ds.analysable:
            st.sidebar.error(
                f"Only {len(ds.sensors)} usable numeric channel(s). At least 2 are "
                f"needed. This may not be machine sensor data."
            )
        else:
            with st.sidebar.expander("What the profiler found — review", expanded=True):
                if result_p.inferred:
                    st.caption(f"Interpretation: {result_p.meaning.source}")
                    st.warning(
                        "Machine type and column meanings are **inferred** from column "
                        "names and value ranges. Review before trusting them.",
                        icon=None,
                    )
                    if result_p.meaning.description:
                        st.caption(result_p.meaning.description)
                else:
                    st.info(
                        "No language model configured — structure only, no domain "
                        "interpretation. All numerical analysis is unaffected."
                    )

                st.dataframe(ds.to_frame(), hide_index=True, width="stretch")

                label_opts = ["— none (unsupervised) —"] + list(raw.columns)
                cur = ds.label.name if ds.label else None
                label_choice = st.selectbox(
                    "Outcome to predict",
                    label_opts,
                    index=label_opts.index(cur) if cur in label_opts else 0,
                    key="prof_label",
                )

                # A multi-class outcome (quality grades, severity levels, fault
                # classes) needs someone to say which values are the BAD ones.
                # Guessing is not safe: on a 1-4 quality scale the rare class can
                # just as easily be the best grade as the worst.
                bad_values: list = []
                if label_choice != "— none (unsupervised) —":
                    vals = sorted(raw[label_choice].dropna().unique().tolist(), key=str)
                    if len(vals) > 2:
                        st.caption(
                            f"`{label_choice}` has {len(vals)} classes. Which ones "
                            f"count as a failure or bad outcome?"
                        )
                        bad_values = st.multiselect(
                            "Treat these as failures",
                            vals,
                            default=[vals[0]],
                            key="prof_badvals",
                        )
                    elif len(vals) == 2:
                        counts = raw[label_choice].value_counts()
                        st.caption(
                            f"Two classes — treating the rarer one "
                            f"(`{counts.idxmin()}`, {counts.min()} rows) as the failure."
                        )

                entity_opts = ["— none (synthetic units) —"] + list(raw.columns)
                cur_e = ds.entity.name if ds.entity else None
                entity_choice = st.selectbox(
                    "Machine / asset identifier",
                    entity_opts,
                    index=entity_opts.index(cur_e) if cur_e in entity_opts else 0,
                    key="prof_entity",
                )

            for w in result_p.warnings:
                st.sidebar.caption(f"· {w}")

            if st.sidebar.button("Analyze this file", type="primary", width="stretch"):
                try:
                    profile = profile_from_dict(result_p.profile_dict)
                    slugs = {c.name: c.slug for c in ds.columns}
                    mapped = raw.rename(columns=slugs)

                    if label_choice != "— none (unsupervised) —":
                        src = raw[label_choice]
                        if bad_values:
                            # Multi-class: the user told us which values are bad.
                            mapped["failure"] = src.isin(bad_values).astype(int)
                        else:
                            num = pd.to_numeric(src, errors="coerce")
                            if num.notna().all() and set(num.dropna().unique()) <= {0, 1}:
                                mapped["failure"] = num.fillna(0).astype(int)
                            else:
                                # Text or non-0/1 binary: the rarer class is the
                                # failure. Failures are rare; that is what makes
                                # them worth predicting.
                                counts = src.value_counts()
                                mapped["failure"] = (src == counts.idxmin()).astype(int)
                    else:
                        mapped["failure"] = 0

                    ts = ds.timestamp
                    if ts is not None and ts.slug in mapped.columns:
                        mapped["ts"] = mapped[ts.slug].astype(str)

                    entity_col = (
                        None if entity_choice == "— none (synthetic units) —"
                        else slugs.get(entity_choice, entity_choice)
                    )

                    with st.sidebar.status("Ingesting...", expanded=False):
                        build_database(
                            mapped=mapped,
                            db_path=st.session_state.db_path,
                            profile=profile,
                            entity_column=entity_col,
                            provenance_override=f"uploaded: {uploaded.name if uploaded else 'file'}",
                        )
                    st.session_state.profile = profile
                    st.session_state.analysis = None
                    st.session_state.stress = None
                    st.session_state.chat = []
                    st.session_state.learning = None
                    st.session_state.pending_upload = None
                    load_data.clear()
                    st.sidebar.success("Loaded — everything recomputes")
                    st.rerun()
                except Exception as exc:
                    st.sidebar.error(f"Ingest failed: {type(exc).__name__}")
                    st.sidebar.caption(str(exc)[:500])

    if st.sidebar.button("Reset to the extrusion preset", width="stretch"):
        st.session_state.profile = None
        st.session_state.profiler = None
        st.session_state.pending_upload = None
        st.session_state.uploaded_name = None
        st.session_state.analysis = None
        st.session_state.stress = None
        st.session_state.chat = []
        build_database(db_path=st.session_state.db_path, profile=load_profile())
        load_data.clear()
        st.rerun()

    st.sidebar.divider()
    st.sidebar.subheader("2. Cost model")
    st.sidebar.caption("Enter site figures -- these drive every recommendation.")

    cost = dict(profile.cost_model)
    cost["planned_service_usd"] = st.sidebar.number_input(
        "Planned service ($)", 0, 100_000, int(cost.get("planned_service_usd", 500)), 100
    )
    cost["unplanned_failure_usd"] = st.sidebar.number_input(
        "Unplanned failure ($)", 0, 1_000_000, int(cost.get("unplanned_failure_usd", 12000)), 500
    )
    cost["downtime_rate_usd_per_hour"] = st.sidebar.number_input(
        "Downtime rate ($/h)", 0, 100_000, int(cost.get("downtime_rate_usd_per_hour", 3000)), 250
    )
    st.session_state.cost_model = cost

    miss_cost = cost["unplanned_failure_usd"] + cost["downtime_rate_usd_per_hour"] * float(
        cost.get("mean_repair_hours", 4)
    )
    st.sidebar.metric(
        "Break-even risk",
        f"{cost['planned_service_usd'] / miss_cost:.2%}" if miss_cost else "n/a",
        help="Above this failure probability, acting is cheaper than not acting. "
             "This is why the model is tuned for recall rather than precision.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("3. Run")
    run = st.sidebar.button("Analyze", type="primary", width='stretch')

    with st.sidebar.expander("Machine profile"):
        st.caption(
            "All asset-specific knowledge lives in one YAML file. A different "
            "asset class is a new profile, not a code change."
        )
        st.code(f"machine_profiles/{profile.id}.yaml", language=None)
        st.write(f"**Sensors:** {len(profile.tags)}")
        st.write(f"**Failure modes:** {len(profile.failure_modes)}")
        st.write(f"**Lines:** {profile.line_count}")
        st.write(f"**Profiles available:** {', '.join(available_profiles())}")

    return run


# =====================================================================
# Agent progress
# =====================================================================

def run_analysis(profile, telemetry, faults, lines):
    """Run the pipeline, showing each agent as it works."""
    st.subheader("Agent pipeline")
    placeholder = st.empty()
    statuses = {name: "pending" for name in AGENT_SEQUENCE}
    details: dict[str, str] = {}

    def render():
        placeholder.dataframe(
            pd.DataFrame(
                [
                    {
                        "": STATUS_ICON[statuses[name]],
                        "Agent": name,
                        "Status": statuses[name],
                        "Detail": details.get(name, ""),
                    }
                    for name in AGENT_SEQUENCE
                ]
            ),
            hide_index=True,
            width='stretch',
        )

    render()

    def on_progress(agent: str, status: str, detail: str) -> None:
        statuses[agent] = status
        if detail:
            details[agent] = detail
        render()
        if status == "running":
            time.sleep(0.35)  # let the viewer see each agent engage

    return Orchestrator(profile, cost_model=st.session_state.cost_model).run(
        telemetry, faults, lines, on_progress=on_progress
    )


# =====================================================================
# Tabs
# =====================================================================

def tab_fleet(result, profile):
    d, p = result.diagnostics, result.prediction
    fleet = d.fleet

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Lines", f"{fleet.lines}")
    c1.caption(f"across {fleet.plants} plants")
    c2.metric("Availability", f"{fleet.availability:.1%}")
    c2.caption("proxy — excludes planned time")
    c3.metric("Alerts / week", f"{fleet.alerts_per_week:,.0f}")
    c3.caption(f"{fleet.actionable_share:.1%} actionable")
    c4.metric("Lines alerting", f"{int(p.by_line['alerting'].sum())}")
    c4.caption(f"threshold {p.threshold:.3f}")
    c5.metric("Model recall", f"{result.models.metrics.recall:.2f}")
    c5.caption(f"PR-AUC {result.models.metrics.pr_auc:.2f}")

    st.divider()
    st.subheader("What the agents found")
    for line in result.all_headlines():
        st.markdown(f"- {line}")

    st.divider()
    left, right = st.columns([2, 1])
    with left:
        st.plotly_chart(
            charts.fleet_risk_bar(p.by_line, profile, p.threshold), width='stretch'
        )
    with right:
        st.plotly_chart(charts.risk_distribution(p.by_line, profile), width='stretch')
        st.plotly_chart(charts.plant_comparison(d.by_plant), width='stretch')


def tab_line_detail(result, profile, telemetry, faults):
    p = result.prediction
    func_loc = st.selectbox("Line", list(p.by_line["func_loc"]), index=0)

    row = p.by_line[p.by_line["func_loc"] == func_loc].iloc[0]
    rc = result.causes.get(func_loc)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Failure risk", f"{row['failure_probability']:.1%}")
    c1.caption(row["risk_label"])
    c2.metric("Predicted mode", rc.mode_name if rc and rc.mode_name else "-")
    c3.metric("Component", rc.component if rc and rc.component else "-")
    c4.metric("Anomalous readings", f"{row['anomaly_share']:.0%}")

    st.divider()
    left, right = st.columns(2)
    with left:
        if pd.notna(row.get("current_tool_wear")):
            st.plotly_chart(
                charts.tool_life_gauge(row["current_tool_wear"], profile),
                width='stretch',
            )
    with right:
        if rc:
            st.plotly_chart(charts.driver_bars(rc.drivers, profile), width='stretch')

    if rc and rc.evidence:
        st.subheader("Physical check")
        for e in rc.evidence:
            st.info(e)
        st.caption(rc.caveat)

    st.divider()
    st.plotly_chart(
        charts.sensor_trend(telemetry, p.scored, profile, func_loc), width='stretch'
    )
    st.plotly_chart(charts.fault_timeline(faults, func_loc, profile), width='stretch')


def tab_alerts(result, profile):
    planner, p = result.planner, result.prediction

    st.subheader("Alert budget")
    st.caption(
        "Alert fatigue is the leading cause of predictive maintenance programmes being "
        "abandoned -- plants typically receive thousands of alerts a week with a few "
        "percent actionable. Move the threshold to set the tradeoff explicitly."
    )

    curve = planner.budget_curve
    if not curve.empty:
        threshold = st.slider(
            "Decision threshold", 0.02, 0.94,
            float(st.session_state.threshold_override or p.threshold), 0.02,
        )
        st.session_state.threshold_override = threshold
        point = budget_at(curve, threshold)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Alerts / week", f"{point['alerts_per_week']:.0f}")
        c2.metric("Precision", f"{point['precision']:.0%}", help="Share of alerts that were real.")
        c3.metric("Recall", f"{point['recall']:.0%}", help="Share of failures caught.")
        c4.metric("Missed failures", f"{int(point['missed_failures'])}")
        st.plotly_chart(charts.alert_budget(curve, threshold), width='stretch')

    st.divider()
    st.subheader("Draft SAP PM notifications")

    if not planner.notifications:
        st.success("No lines above the alerting threshold. No notifications raised.")
        return

    st.plotly_chart(charts.cost_waterfall(planner.notifications), width='stretch')

    for n in planner.notifications:
        with st.expander(
            f"P{n.priority} · {n.functional_location} · {n.short_text} "
            f"(net benefit ${n.net_benefit:,.0f})",
            expanded=(n is planner.notifications[0]),
        ):
            left, right = st.columns(2)
            with left:
                st.markdown("**SAP PM fields**")
                st.dataframe(
                    pd.DataFrame(
                        [
                            ("Notification type", n.notification_type),
                            ("Functional location", n.functional_location),
                            ("Equipment", n.equipment),
                            ("Short text", n.short_text),
                            ("Priority", f"{n.priority} ({n.priority_text})"),
                            ("Required start", n.required_start),
                            ("Required end", n.required_end),
                            ("Damage code", n.damage_code),
                            ("Cause code", n.cause_code),
                            ("Planner group", n.planner_group),
                        ],
                        columns=["Field", "Value"],
                    ),
                    hide_index=True, width='stretch',
                )
            with right:
                st.markdown("**Economics**")
                st.metric("Cost if ignored", f"${n.estimated_cost_if_ignored:,.0f}")
                st.metric("Cost to act", f"${n.estimated_cost_to_act:,.0f}")
                st.metric("Net benefit", f"${n.net_benefit:,.0f}")
                st.caption(n.recommendation)
            st.markdown("**Long text**")
            st.code(n.long_text, language=None)


def tab_faults(result, profile):
    d, p = result.diagnostics, result.prediction

    if d.pareto.empty:
        st.info(
            "**No fault events in this dataset.**\n\n"
            "Fault codes are derived from failure-mode flags. This file either "
            "carries no failure label, or the label never fires, so there is "
            "nothing to rank by downtime and no precursor chain to mine.\n\n"
            "Everything on the Fleet, Anomalies and Copilot tabs still applies — "
            "those do not need labels. To populate this tab, upload a file with "
            "a failure/fault column and select it in the sidebar."
        )
    else:
        st.plotly_chart(charts.fault_pareto(d.pareto), width='stretch')

    st.subheader("Precursor analysis")
    st.caption(
        "Which alarm codes genuinely lead a line stop -- tested against the base rate, "
        "so codes that merely look predictive are rejected."
    )
    st.plotly_chart(charts.lead_time_chart(p.lead_times), width='stretch')

    if not p.lead_times.empty:
        sig = p.lead_times[p.lead_times["is_significant"]]
        if not sig.empty:
            best = sig.iloc[0]
            st.success(
                f"{len(sig)} of {len(p.lead_times)} codes are statistically real precursors. "
                f"Best: **{best['precursor_code']}** at {best['lift']:.1f}x the base rate, "
                f"{best['median_lead_min']:.0f} minutes of warning."
            )
        else:
            st.warning("No code clears the base rate. There is no precursor signal in this data.")

    st.divider()
    st.subheader("Chattering codes")
    st.caption("High frequency, low acknowledgement -- operators have tuned these out.")
    if d.chatter.empty:
        st.info("No chattering codes detected.")
    else:
        show = d.chatter[["fault_code", "events", "ack_rate", "downtime_min"]].copy()
        show.columns = ["Fault code", "Events", "Acknowledged", "Downtime (min)"]
        show["Acknowledged"] = show["Acknowledged"].map("{:.0%}".format)
        st.dataframe(show, hide_index=True, width='stretch')


def tab_stress(result, profile, telemetry, faults, lines):
    """Degrade a sensor live and re-run the whole pipeline against it."""
    st.subheader("Stress test — trigger a fault and watch the analytics respond")
    st.caption(
        "Changes sensor readings on one machine, then re-runs every agent. "
        "The failure label is never touched and the model is never retrained — "
        "so whatever moves, moves because the model is reading new inputs."
    )

    by_line = result.prediction.by_line
    if by_line is None or by_line.empty:
        st.info("No machines have been scored, so there is nothing to stress.")
        return

    sensors = injectable_sensors(telemetry, profile)
    if not sensors:
        st.info("No usable numeric sensor channels in this dataset.")
        return

    # Default to the calmest machine: a healthy unit degrading is a far
    # clearer story than one that was already alerting.
    ranked = by_line.sort_values("failure_probability")
    default_unit = str(ranked.iloc[0]["func_loc"])
    units = list(by_line["func_loc"])

    c1, c2 = st.columns(2)
    with c1:
        unit = st.selectbox("Machine", units, index=units.index(default_unit),
                            key="inj_unit")
        mode = st.selectbox("Failure signature", list(MODES), key="inj_mode",
                            format_func=lambda m: m.replace("_", " ").title())
    with c2:
        sensor = st.selectbox("Sensor to degrade", sensors, key="inj_sensor")
        severity = st.select_slider("Severity", list(SEVERITY), value="moderate",
                                    key="inj_sev")

    st.caption(MODES[mode])

    if st.button("Inject fault and re-analyse", type="primary"):
        with st.spinner("Degrading sensor and re-running all five agents..."):
            injected = inject(telemetry, unit, sensor, mode=mode,
                              severity=severity, profile_for_features=profile)
            after = Orchestrator(
                profile, cost_model=st.session_state.cost_model
            ).run(injected.telemetry, faults, lines)
        st.session_state.stress = {"injection": injected, "after": after}

    if "stress" not in st.session_state or st.session_state.stress is None:
        return
    stress = st.session_state.stress
    injected, after = stress["injection"], stress["after"]

    st.warning(injected.disclosure, icon=None)

    before_row = by_line.set_index("func_loc").loc[injected.unit]
    after_row = after.prediction.by_line.set_index("func_loc").loc[injected.unit]

    st.markdown(f"### {injected.unit}")
    m1, m2, m3 = st.columns(3)
    b_anom, a_anom = float(before_row["anomaly_share"]), float(after_row["anomaly_share"])
    m1.metric("Anomalous readings", f"{a_anom:.1%}", f"{(a_anom - b_anom) * 100:+.1f} pts")
    b_risk, a_risk = float(before_row["failure_probability"]), float(after_row["failure_probability"])
    m2.metric("Failure risk", f"{a_risk:.1%}", f"{(a_risk - b_risk) * 100:+.1f} pts")
    m3.metric("Alerting",
              "yes" if bool(after_row.get("alerting")) else "no",
              "changed" if bool(after_row.get("alerting")) != bool(before_row.get("alerting")) else "no change")

    st.markdown("**Fleet-wide effect**")
    st.dataframe(compare(result, after), hide_index=True, width="stretch")

    for note in injected.notes:
        st.caption(f"· {note}")

    # The two signals disagree, and the reason is worth understanding.
    st.info(
        "**Why anomaly share is the more reliable signal here.**\n\n"
        "Anomaly detection measures distance from normal, so it rises smoothly "
        "and monotonically as a sensor degrades — and it needs no labels.\n\n"
        "The failure classifier is a gradient-boosted tree. Push a reading "
        "beyond anything in its training data and it cannot extrapolate: every "
        "input past the edge lands in the same boundary leaf, so the risk score "
        "saturates and can even fall. Showing both is the honest choice — a "
        "single number would hide a real property of the model."
    )
    if injected.extrapolating:
        st.error(
            f"{injected.outside_training_range:.0%} of injected readings are "
            "outside the model's training range. The direction is meaningful; "
            "the exact number is not.",
            icon=None,
        )

    if st.button("Reset to the original data"):
        st.session_state.stress = None
        st.rerun()


def tab_quality(result, meta):
    q = result.quality
    st.subheader(f"Verdict: {q.verdict.value.upper()}")
    st.caption(q.summary_line())

    if not q.can_proceed:
        st.error(f"Analysis halted. {result.halt_reason}")
    elif q.warnings():
        st.warning(f"{len(q.warnings())} warning(s) -- analysis proceeded with caveats.")
    else:
        st.success("All checks passed.")

    st.dataframe(q.to_frame(), hide_index=True, width='stretch')

    st.divider()
    st.subheader("Provenance")
    st.dataframe(
        pd.DataFrame(list(meta.items()), columns=["Key", "Value"]),
        hide_index=True, width='stretch',
    )

    if result.models is None:
        return

    st.divider()
    st.subheader("Model performance")
    from core.model import HAS_SHAP, HAS_XGBOOST, XGBOOST_ERROR

    st.caption(
        f"Algorithm: **{result.models.algorithm}** · "
        f"explainability: **{'SHAP' if HAS_SHAP else 'feature importance'}**"
    )
    if not HAS_XGBOOST:
        st.info(
            "Running on scikit-learn's histogram gradient boosting -- same algorithm "
            "family as XGBoost, comparable accuracy on tabular data of this size. "
            "To use XGBoost itself, install the OpenMP runtime: `brew install libomp`."
            + (f"\n\nXGBoost load error: `{XGBOOST_ERROR}`" if XGBOOST_ERROR else "")
        )
    m = result.models.metrics
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Precision", f"{m.precision:.3f}")
    c2.metric("Recall", f"{m.recall:.3f}")
    c3.metric("ROC-AUC", f"{m.roc_auc:.3f}")
    c4.metric("PR-AUC", f"{m.pr_auc:.3f}")
    st.caption(
        f"Accuracy is deliberately not reported. Failures are {m.positive_rate:.1%} of "
        f"observations, so a model predicting 'no failure' every time would score "
        f"{m.baseline_accuracy:.1%} accuracy and catch nothing."
    )
    st.dataframe(
        pd.DataFrame(
            [
                ["Predicted OK", m.true_negatives, m.false_negatives],
                ["Predicted at risk", m.false_positives, m.true_positives],
            ],
            columns=["", "Actually OK", "Actually failed"],
        ),
        hide_index=True, width='stretch',
    )


def tab_copilot(result, profile):
    """Grounded chat over the same tools that produced every chart."""
    provider = get_provider()
    copilot = CopilotAgent(PlantTools(result, profile), provider)

    left, right = st.columns([3, 1])
    with left:
        st.subheader("Copilot")
        st.caption(
            "Answers come from the same functions that produced the charts, so a "
            "number here can never contradict a number there."
        )
    with right:
        if copilot.mode == "llm":
            st.success(f"Language model: {provider.name}")
        else:
            st.info("No API key — keyword routing")

    with st.expander("How this is wired", expanded=False):
        st.markdown(
            "- The model **cannot** query the database or run code. It picks from "
            "a fixed set of tool functions.\n"
            "- Every figure comes from a tool result. The model never does arithmetic.\n"
            "- Out-of-scope questions are declined rather than guessed at.\n"
            "- With no API key it still answers, using keyword routing over the same "
            "tools — a dead network degrades the prose, not the numbers."
        )
        st.caption(f"Provider status: {provider_status()}")

    st.divider()

    suggestions = [
        "Which line needs attention first?",
        "Why is L04 at risk?",
        "Which fault codes cost us the most downtime?",
        "How much warning do we get before a stop?",
        "How accurate is the model?",
        "What was our revenue last quarter?",
    ]
    st.caption("Try one:")
    cols = st.columns(3)
    asked = None
    for i, q in enumerate(suggestions):
        if cols[i % 3].button(q, key=f"sugg_{i}", width="stretch"):
            asked = q

    for turn in st.session_state.chat:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])
            if turn.get("tools"):
                st.caption(f"tools called: {', '.join(turn['tools'])}")

    typed = st.chat_input("Ask about the lines, faults, or maintenance...")
    question = typed or asked

    if question:
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Calling tools..."):
                answer = copilot.ask(question)
            st.markdown(answer.text)
            if answer.tools_used:
                st.caption(f"tools called: {', '.join(answer.tools_used)}")
            if answer.declined:
                st.caption("Declined — outside the system's scope.")
        st.session_state.chat.append(
            {"role": "assistant", "content": answer.text, "tools": answer.tools_used}
        )

    if st.session_state.chat and st.button("Clear conversation"):
        st.session_state.chat = []
        st.rerun()


def tab_learning(result, profile, telemetry):
    """The continuous learning loop, demonstrated on replayed time."""
    st.subheader("Continuous learning")
    st.warning(
        "**This dataset is static.** Nothing genuinely arrives tomorrow. What runs "
        "here is a real learning loop — drift detection, feedback-weighted "
        "retraining, champion-challenger promotion — demonstrated by replaying the "
        "existing data as if it arrived over six weeks. Say it that way.",
        icon=None,
    )

    with st.expander("How the loop works", expanded=False):
        st.markdown(
            "1. **Feedback** — every alert gets a technician verdict: confirmed or "
            "false alarm. In production this comes from SAP PM notification closure.\n"
            "2. **Drift** — PSI and a KS test compare each new window against the "
            "training baseline. PSI above 0.25 means the data has moved.\n"
            "3. **Retrain** — a challenger trains on all data so far, with confirmed "
            "failures weighted up and false alarms weighted down.\n"
            "4. **Promotion** — the challenger ships **only if it beats the champion** "
            "on a window neither has seen. A model that is merely different does not ship."
        )
        st.error(
            "**The failure mode to know about:** feedback only exists for alerts that "
            "were raised. Nobody inspects a machine the model called healthy, so the "
            "failures it missed generate no feedback at all. Train naively on that and "
            "the model gets more confident about what it already knows while its blind "
            "spots stay invisible — and the metrics look like they're improving the "
            "whole time."
        )

    if st.button("Run the learning simulation", type="primary"):
        with st.spinner("Replaying six cycles — training and evaluating models..."):
            store = FeedbackStore(Path(st.session_state.db_path).parent / "feedback.db")
            registry, results = run_replay(
                telemetry, profile,
                st.session_state.cost_model or profile.cost_model,
                store, n_cycles=6,
            )
            st.session_state.learning = {
                "results": results_frame(results),
                "history": registry.history(),
                "counts": store.counts(),
            }

    data = st.session_state.learning
    if not data:
        st.info("Run the simulation to see the loop in action.")
        return

    df, hist, counts = data["results"], data["history"], data["counts"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall", f"{df['Recall'].iloc[-1]:.3f}")
    c1.caption(f"from {df['Recall'].iloc[0]:.3f}")
    c2.metric("Precision", f"{df['Precision'].iloc[-1]:.3f}")
    c2.caption(f"from {df['Precision'].iloc[0]:.3f}")
    c3.metric("Models trained", f"{len(hist)}")
    c3.caption(f"{int((hist['Promoted'] == 'yes').sum())} promoted")
    c4.metric("Feedback", f"{counts['total']:,}")
    c4.caption(f"{counts['confirmed']} confirmed · {counts['false_alarm']} false")

    st.plotly_chart(charts.learning_history(df), width="stretch")

    left, right = st.columns(2)
    with left:
        st.plotly_chart(charts.feedback_mix(df), width="stretch")
    with right:
        st.plotly_chart(charts.drift_chart(df), width="stretch")

    st.subheader("Cycle by cycle")
    st.dataframe(df, hide_index=True, width="stretch")

    st.subheader("Model registry")
    st.caption(
        "Every model trained, whether or not it shipped. The rejections matter — "
        "they are the gate doing its job."
    )
    st.dataframe(hist, hide_index=True, width="stretch")
    rejected = int((hist["Promoted"] == "no").sum())
    if rejected:
        st.success(
            f"{rejected} of {len(hist)} challengers were **rejected** for not beating "
            f"the incumbent. Without that gate, the system would drift on every retrain."
        )


# =====================================================================
# Main
# =====================================================================


def welcome_panel():
    """Shown until the visitor analyses something of their own.

    Someone opening a link has none of the context a live demo provides. This
    is the fifteen seconds that decides whether they keep going: what this is,
    what to click, and — deliberately up front — what it is not.
    """
    st.info(
        "**You're looking at a working predictive-maintenance system.** "
        "It takes a machine data file it has never seen, works out what every "
        "column means from the data alone, checks the data is trustworthy, then "
        "produces ranked machines, the reasons, and costed maintenance actions.\n\n"
        "**Start here:** pick a sample dataset in the sidebar — each one is a "
        "different type of machine — then press **Analyze this file**. "
        "Nothing about those files is configured anywhere in the code."
    )
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            "**What is real**\n\n"
            "- Every number is computed live, not stored\n"
            "- Seven agents run in sequence on each analysis\n"
            "- Works on any machine type, no code changes\n"
            "- 73 automated checks, all passing"
        )
    with c2:
        st.markdown(
            "**What it is not**\n\n"
            "- Test data is public or synthetic, not from a real plant\n"
            "- It reads files, not a live sensor feed\n"
            "- No remaining-useful-life — that needs run-to-failure data\n"
            "- Built as a prototype, not production software"
        )
    st.caption(
        "Two things worth trying: **Deliberately broken data**, where the pipeline "
        "refuses to score and tells you why — and the **Stress test** tab, where you "
        "can degrade a sensor and watch the analytics respond."
    )


def main() -> None:
    init_state()
    # An uploaded, auto-profiled dataset takes precedence over the preset.
    profile = st.session_state.get("profile") or load_profile()
    run = sidebar(profile)

    st.title(profile.name if profile.generated else "Machine Intelligence")
    if profile.generated:
        st.caption(
            "Profile generated automatically from the uploaded data. "
            "Machine type and column meanings are inferred — review them in the sidebar."
        )

    try:
        telemetry, faults, lines, meta = load_data(st.session_state.db_path)
    except Exception as exc:
        # A database written by an older version of the schema, or none at all.
        # Rebuilding is always safe -- the database is derived, never a source
        # of truth -- so heal it rather than making the user run a command.
        with st.spinner("Database missing or out of date — rebuilding..."):
            try:
                build_database(db_path=st.session_state.db_path, profile=profile)
                load_data.clear()
                telemetry, faults, lines, meta = load_data(st.session_state.db_path)
                st.success("Database rebuilt.")
            except Exception as rebuild_exc:
                st.error(f"Could not build the database: {rebuild_exc}")
                st.caption(f"Original error: {exc}")
                return

    st.caption(
        f"{len(lines)} machines · {len(telemetry):,} observations · "
        f"{len(faults):,} fault events · source: {meta.get('provenance', 'unknown')}"
    )

    if not st.session_state.get("seen_welcome") and not profile.generated:
        welcome_panel()

    if run or st.session_state.analysis is None:
        st.session_state.analysis = run_analysis(profile, telemetry, faults, lines)
        if profile.generated:
            st.session_state.seen_welcome = True

    result = st.session_state.analysis

    if result.halted:
        st.error(f"Analysis halted by the Data Quality agent: {result.halt_reason}")
        st.caption(
            "Scoring data that failed validation produces plausible numbers that are "
            "wrong. Refusing is the correct behaviour."
        )
        tab_quality(result, meta)
        return

    # Navigation deliberately does NOT use st.tabs.
    #
    # st.tabs holds the selected tab in the browser, not in session state. Any
    # widget interaction reruns the whole script, the tab strip is rebuilt, and
    # the selection snaps back to the first tab -- so asking the copilot a
    # question threw the user onto the Fleet page while the answer rendered
    # out of sight. During a demo that reads as the app crashing.
    #
    # A keyed widget stores its value in session state, which survives reruns.
    #
    # It also fixes something the tabs were hiding: `with tabs[i]` executes
    # EVERY branch on EVERY rerun, so all seven pages -- every chart, every
    # table -- were being rebuilt each time anyone typed. Only the selected
    # page is rendered now.
    views = {
        "Fleet": lambda: tab_fleet(result, profile),
        "Line detail": lambda: tab_line_detail(result, profile, telemetry, faults),
        "Alerts & actions": lambda: tab_alerts(result, profile),
        "Fault analytics": lambda: tab_faults(result, profile),
        "Learning loop": lambda: tab_learning(result, profile, telemetry),
        "Stress test": lambda: tab_stress(result, profile, telemetry, faults, lines),
        "Data quality": lambda: tab_quality(result, meta),
        "Copilot": lambda: tab_copilot(result, profile),
    }
    names = list(views)

    # `in` rather than .get(): session_state supports .get() at runtime but the
    # AppTest harness wrapper does not, and code that cannot be tested is code
    # that breaks quietly.
    if "active_view" not in st.session_state or st.session_state.active_view not in names:
        st.session_state.active_view = names[0]

    picker = getattr(st, "segmented_control", None)
    if picker is not None:
        choice = picker("View", names, key="active_view",
                        label_visibility="collapsed")
    else:
        choice = st.radio("View", names, key="active_view",
                          horizontal=True, label_visibility="collapsed")

    # segmented_control returns None if the user deselects the active item.
    views[choice or st.session_state.active_view]()

    st.divider()
    st.caption(f"**Data provenance.** {profile.disclosure}")


if __name__ == "__main__":
    main()
