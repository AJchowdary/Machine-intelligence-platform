"""Plotly figures.

Colour is used as information, not decoration: every chart that encodes risk
uses the same three colours defined in the machine profile, so red always means
the same thing everywhere in the interface. Inconsistent colour language is a
fast way to make a dashboard untrustworthy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from core.profile import MachineProfile

GRID = "rgba(128,128,128,0.15)"
NEUTRAL = "#7f7f7f"
ACCENT = "#1f77b4"
NUISANCE = "#c7c7c7"

LAYOUT = dict(
    template="plotly_white",
    margin=dict(l=50, r=25, t=50, b=45),
    font=dict(size=12),
    hovermode="closest",
)


def _empty(message: str, hint: str = "", height: int = 340) -> go.Figure:
    """A readable placeholder instead of a crash.

    An empty result is a legitimate outcome, not an error: a plant with no
    recorded faults, a file with no labels, a model with nothing to explain.
    Charting code that assumes its input has rows turns "nothing happened"
    into a red traceback, which reads as a broken product.

    The hint matters as much as the message. "No fault events" leaves the
    viewer guessing; "no failure label in this file, so no events could be
    derived" tells them what to upload next.
    """
    text = f"<b>{message}</b>" + (f"<br><span style='font-size:12px'>{hint}</span>" if hint else "")
    fig = go.Figure()
    fig.add_annotation(
        text=text, xref="paper", yref="paper", x=0.5, y=0.5,
        showarrow=False, align="center", font=dict(size=14, color="#6b7280"),
    )
    fig.update_layout(height=height, xaxis_visible=False, yaxis_visible=False, **LAYOUT)
    return fig


def _tier_colors(profile: MachineProfile) -> dict[str, str]:
    return {t.id: t.color for t in profile.risk_tiers}


# =====================================================================
# Fleet
# =====================================================================

def fleet_risk_bar(by_line: pd.DataFrame, profile: MachineProfile, threshold: float) -> go.Figure:
    """Every line ranked by failure probability, coloured by tier."""
    if by_line is None or by_line.empty:
        return _empty("No machines to rank", "The pipeline produced no per-machine rows.")

    colors = _tier_colors(profile)
    df = by_line.sort_values("failure_probability", ascending=True)

    fig = go.Figure(
        go.Bar(
            x=df["failure_probability"] * 100,
            y=df["func_loc"],
            orientation="h",
            marker_color=[colors.get(t, NEUTRAL) for t in df["risk_tier"]],
            text=[f"{p:.1%}" for p in df["failure_probability"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Risk: %{x:.1f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=threshold * 100,
        line=dict(color="#d62728", dash="dash", width=2),
        annotation_text=f"alert threshold {threshold:.1%}",
        annotation_position="top",
    )
    fig.update_layout(
        title="Failure risk by line",
        xaxis_title="Failure probability (%)",
        yaxis_title=None,
        height=max(320, 32 * len(df)),
        showlegend=False,
        **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    return fig


def plant_comparison(by_plant: pd.DataFrame) -> go.Figure:
    """Failure rate and downtime side by side, per plant."""
    if by_plant is None or by_plant.empty:
        return _empty("No site breakdown", "This file has one site, or no site column was found.")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=by_plant["plant_name"],
            y=by_plant["failure_rate"] * 100,
            name="Failure rate (%)",
            marker_color=ACCENT,
            hovertemplate="%{x}<br>Failure rate: %{y:.2f}%<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=by_plant["plant_name"],
            y=by_plant["real_downtime_min"] / 60,
            name="Fault downtime (h)",
            mode="markers+lines",
            marker=dict(size=12, color="#d62728"),
            hovertemplate="%{x}<br>Downtime: %{y:,.0f} h<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.update_layout(title="Plant comparison", height=340,
                      legend=dict(orientation="h", y=1.12, x=0), **LAYOUT)
    fig.update_yaxes(title_text="Failure rate (%)", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Fault downtime (h)", secondary_y=True, showgrid=False)
    return fig


def risk_distribution(by_line: pd.DataFrame, profile: MachineProfile) -> go.Figure:
    """How the fleet splits across risk tiers."""
    if by_line is None or by_line.empty:
        return _empty("No risk distribution", "No machines were scored.")

    colors = _tier_colors(profile)
    labels = {t.id: t.label for t in profile.risk_tiers}
    counts = by_line["risk_tier"].value_counts()
    order = [t.id for t in profile.risk_tiers if t.id in counts.index]

    fig = go.Figure(
        go.Pie(
            labels=[labels[t] for t in order],
            values=[counts[t] for t in order],
            marker_colors=[colors[t] for t in order],
            hole=0.55,
            textinfo="label+value",
            hovertemplate="%{label}: %{value} lines<extra></extra>",
        )
    )
    fig.update_layout(title="Fleet risk distribution", height=320,
                      showlegend=False, **LAYOUT)
    return fig


# =====================================================================
# Line detail
# =====================================================================

def sensor_trend(
    telemetry: pd.DataFrame,
    scored: pd.DataFrame,
    profile: MachineProfile,
    func_loc: str,
    channels: list[str] | None = None,
) -> go.Figure:
    """Sensor traces for one line with anomalies and failures marked.

    Anomaly and failure markers are overlaid rather than shown on a separate
    chart, because the question an engineer is actually asking is "what were
    the readings doing when it went wrong?"
    """
    data = telemetry[telemetry["func_loc"] == func_loc].sort_values("ts")
    marks = scored[scored["func_loc"] == func_loc].sort_values("ts")
    channels = channels or [t.name for t in profile.numeric_tags][:4]
    ts = pd.to_datetime(data["ts"], format="mixed")

    fig = make_subplots(
        rows=len(channels), cols=1, shared_xaxes=True, vertical_spacing=0.04,
        subplot_titles=[
            f"{profile.label_for(c)} ({profile.unit_for(c)})" if profile.unit_for(c)
            else profile.label_for(c)
            for c in channels
        ],
    )

    for i, channel in enumerate(channels, start=1):
        if channel not in data.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=ts, y=data[channel], mode="lines", name=profile.label_for(channel),
                line=dict(width=1.4, color=ACCENT), showlegend=False,
                hovertemplate="%{x|%b %d %H:%M}<br>%{y:,.1f}<extra></extra>",
            ),
            row=i, col=1,
        )

        # Anomalies
        if not marks.empty and "is_anomaly" in marks.columns:
            anom = marks[marks["is_anomaly"] == 1]
            if not anom.empty:
                joined = data.merge(anom[["ts"]], on="ts", how="inner")
                if not joined.empty and channel in joined.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=pd.to_datetime(joined["ts"], format="mixed"),
                            y=joined[channel], mode="markers",
                            marker=dict(size=6, color="#ff7f0e", symbol="diamond"),
                            name="Anomaly", showlegend=(i == 1),
                            hovertemplate="Anomaly<br>%{x|%b %d %H:%M}<extra></extra>",
                        ),
                        row=i, col=1,
                    )

        # Actual failures
        if "failure" in data.columns:
            fails = data[data["failure"] == 1]
            if not fails.empty and channel in fails.columns:
                fig.add_trace(
                    go.Scatter(
                        x=pd.to_datetime(fails["ts"], format="mixed"),
                        y=fails[channel], mode="markers",
                        marker=dict(size=8, color="#d62728", symbol="x"),
                        name="Failure", showlegend=(i == 1),
                        hovertemplate="FAILURE<br>%{x|%b %d %H:%M}<extra></extra>",
                    ),
                    row=i, col=1,
                )

    fig.update_layout(
        title=f"Sensor history -- {func_loc}",
        height=190 * len(channels),
        legend=dict(orientation="h", y=1.06, x=0),
        **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def tool_life_gauge(current_wear: float, profile: MachineProfile) -> go.Figure:
    """Screw/die wear against the 200-240 min service window."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(current_wear),
            number={"suffix": " min"},
            title={"text": "Screw/die wear since service"},
            gauge={
                "axis": {"range": [0, 260]},
                "bar": {"color": ACCENT},
                "steps": [
                    {"range": [0, 200], "color": "#e8f5e9"},
                    {"range": [200, 240], "color": "#fff3e0"},
                    {"range": [240, 260], "color": "#ffebee"},
                ],
                "threshold": {
                    "line": {"color": "#d62728", "width": 3},
                    "thickness": 0.8,
                    "value": 220,
                },
            },
        )
    )
    fig.update_layout(height=260, **LAYOUT)
    return fig


def fault_timeline(faults: pd.DataFrame, func_loc: str, profile: MachineProfile) -> go.Figure:
    """Every fault event on one line, real faults separated from noise."""
    data = faults[faults["func_loc"] == func_loc].copy()
    if data.empty:
        return go.Figure().update_layout(title="No fault events", height=300, **LAYOUT)

    data["_ts"] = pd.to_datetime(data["ts"], format="mixed")
    real = data[data["is_nuisance"] == 0]
    noise = data[data["is_nuisance"] == 1]

    fig = go.Figure()
    if not noise.empty:
        fig.add_trace(
            go.Scatter(
                x=noise["_ts"], y=noise["fault_code"], mode="markers",
                marker=dict(size=6, color=NUISANCE, symbol="circle"),
                name="Nuisance alarm",
                hovertemplate="%{y}<br>%{x|%b %d %H:%M}<extra></extra>",
            )
        )
    if not real.empty:
        fig.add_trace(
            go.Scatter(
                x=real["_ts"], y=real["fault_code"], mode="markers",
                marker=dict(size=12, color="#d62728", symbol="x"),
                name="Line stop",
                hovertemplate="%{y}<br>%{x|%b %d %H:%M}<br>%{customdata:.0f} min<extra></extra>",
                customdata=real["duration_min"],
            )
        )
    fig.update_layout(
        title=f"Fault events -- {func_loc}",
        height=380, legend=dict(orientation="h", y=1.1, x=0),
        xaxis_title=None, yaxis_title=None, **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    return fig


# =====================================================================
# Fault analytics
# =====================================================================

def fault_pareto(pareto: pd.DataFrame, top_n: int = 10) -> go.Figure:
    """Downtime minutes by code, with the cumulative curve.

    Ranked by downtime, not by event count. Ranking by count surfaces whichever
    nuisance alarm is loudest; ranking by downtime surfaces what costs money.
    """
    if pareto is None or pareto.empty:
        return _empty("No fault events to rank", "Fault events are derived from failure-mode flags. This file has none, so there is nothing to rank by downtime.")

    df = pareto.head(top_n).copy()
    colors = ["#d62728" if n == 0 else NUISANCE for n in df["is_nuisance"]]

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Bar(
            x=df["fault_code"], y=df["downtime_min"] / 60,
            marker_color=colors, name="Downtime (h)",
            hovertemplate="<b>%{x}</b><br>%{y:,.0f} h<br>%{customdata} events<extra></extra>",
            customdata=df["events"],
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=df["fault_code"], y=df["cumulative_share"] * 100,
            mode="lines+markers", name="Cumulative %",
            line=dict(color="#1f1f1f", width=2), marker=dict(size=7),
            hovertemplate="%{y:.0f}% cumulative<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_hline(y=80, line=dict(color=NEUTRAL, dash="dot"), secondary_y=True)
    fig.update_layout(
        title="Fault Pareto -- downtime hours (red = genuine line stop, grey = nuisance)",
        height=400, legend=dict(orientation="h", y=1.12, x=0), **LAYOUT,
    )
    fig.update_yaxes(title_text="Downtime (h)", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Cumulative %", secondary_y=True, range=[0, 105], showgrid=False)
    fig.update_xaxes(tickangle=-35)
    return fig


def lead_time_chart(lead_times: pd.DataFrame) -> go.Figure:
    """Precursor lift against the base rate.

    The reference line at 1.0 is the whole point: codes near it are noise
    regardless of how high their raw precision looks.
    """
    if lead_times.empty:
        return go.Figure().update_layout(title="No precursor analysis available", height=340, **LAYOUT)

    df = lead_times.sort_values("lift", ascending=True)
    colors = ["#2ca02c" if s else NUISANCE for s in df["is_significant"]]

    fig = go.Figure(
        go.Bar(
            x=df["lift"], y=df["precursor_code"], orientation="h",
            marker_color=colors,
            text=[
                f"{lead:.0f} min ahead" if sig else ""
                for lead, sig in zip(df["median_lead_min"], df["is_significant"])
            ],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>Lift: %{x:.2f}x base rate<br>"
                "Precision: %{customdata[0]:.0%}<br>Occurrences: %{customdata[1]:,}<extra></extra>"
            ),
            customdata=np.stack([df["precision"], df["occurrences"]], axis=-1),
        )
    )
    fig.add_vline(
        x=1.0, line=dict(color="#d62728", dash="dash", width=2),
        annotation_text="no better than chance", annotation_position="top",
    )
    fig.update_layout(
        title="Precursor signal strength (green = statistically real)",
        xaxis_title="Lift vs. base rate", height=max(340, 30 * len(df)),
        showlegend=False, **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    return fig


# =====================================================================
# Decisions
# =====================================================================

def alert_budget(curve: pd.DataFrame, threshold: float) -> go.Figure:
    """Alerts per week and precision across thresholds, with the operating point.

    This is the alert-fatigue control. Teams abandon predictive maintenance
    when they drown in false dispatches, so the tradeoff should be visible and
    adjustable rather than buried in a config file.
    """
    if curve.empty:
        return go.Figure().update_layout(title="No budget curve", height=380, **LAYOUT)

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"], y=curve["alerts_per_week"],
            name="Alerts / week", line=dict(color="#ff7f0e", width=2.5),
            hovertemplate="threshold %{x:.2f}<br>%{y:.0f} alerts/week<extra></extra>",
        ),
        secondary_y=False,
    )
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"], y=curve["precision"] * 100,
            name="Precision (%)", line=dict(color="#2ca02c", width=2.5),
            hovertemplate="threshold %{x:.2f}<br>%{y:.0f}% precision<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_trace(
        go.Scatter(
            x=curve["threshold"], y=curve["recall"] * 100,
            name="Recall (%)", line=dict(color=ACCENT, width=2.5, dash="dot"),
            hovertemplate="threshold %{x:.2f}<br>%{y:.0f}% recall<extra></extra>",
        ),
        secondary_y=True,
    )
    fig.add_vline(
        x=threshold, line=dict(color="#d62728", dash="dash", width=2),
        annotation_text=f"operating point {threshold:.3f}", annotation_position="top right",
    )
    fig.update_layout(
        title="Alert budget -- volume against precision",
        xaxis_title="Decision threshold", height=400,
        legend=dict(orientation="h", y=1.12, x=0), **LAYOUT,
    )
    fig.update_yaxes(title_text="Alerts / week", secondary_y=False, gridcolor=GRID)
    fig.update_yaxes(title_text="Precision & recall (%)", secondary_y=True,
                     range=[0, 105], showgrid=False)
    return fig


def driver_bars(drivers, profile: MachineProfile) -> go.Figure:
    """SHAP contributions for one line."""
    if not drivers:
        return go.Figure().update_layout(title="No drivers identified", height=250, **LAYOUT)

    labels = [d.label for d in drivers][::-1]
    values = [d.shap_value for d in drivers][::-1]
    colors = ["#d62728" if v > 0 else "#2ca02c" for v in values]

    fig = go.Figure(
        go.Bar(
            x=values, y=labels, orientation="h", marker_color=colors,
            text=[f"{d.value:,.1f} {d.unit or ''}".strip() for d in drivers][::-1],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP %{x:+.3f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
    fig.update_layout(
        title="What is driving this score (red = raises risk)",
        xaxis_title="SHAP contribution", height=260, showlegend=False, **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    return fig


def cost_waterfall(notifications) -> go.Figure:
    """Exposure vs. cost of acting, per notification."""
    if not notifications:
        return go.Figure().update_layout(title="No notifications", height=300, **LAYOUT)

    names = [n.functional_location for n in notifications]
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=names, y=[n.estimated_cost_if_ignored for n in notifications],
        name="Cost if ignored", marker_color="#d62728",
        hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=names, y=[n.estimated_cost_to_act for n in notifications],
        name="Cost to act", marker_color="#2ca02c",
        hovertemplate="%{x}<br>$%{y:,.0f}<extra></extra>",
    ))
    fig.update_layout(
        title="Economics of acting", barmode="group", height=330,
        yaxis_title="USD", legend=dict(orientation="h", y=1.12, x=0), **LAYOUT,
    )
    fig.update_yaxes(gridcolor=GRID)
    return fig


# =====================================================================
# Learning loop
# =====================================================================

def learning_history(results_df: pd.DataFrame) -> go.Figure:
    """Recall and precision across retrain cycles.

    Markers show where a challenger was actually promoted. The flat stretches
    matter as much as the rises: they are cycles where a new model was trained
    and REJECTED for not beating the incumbent.
    """
    if results_df.empty:
        return go.Figure().update_layout(title="No learning history", height=380, **LAYOUT)

    promoted = results_df[results_df["Promoted"] == "yes"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=results_df["Cycle"], y=results_df["Recall"] * 100,
            mode="lines+markers", name="Recall (%)",
            line=dict(color=ACCENT, width=3), marker=dict(size=8),
            hovertemplate="cycle %{x}<br>recall %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=results_df["Cycle"], y=results_df["Precision"] * 100,
            mode="lines+markers", name="Precision (%)",
            line=dict(color="#2ca02c", width=3, dash="dot"), marker=dict(size=8),
            hovertemplate="cycle %{x}<br>precision %{y:.1f}%<extra></extra>",
        )
    )
    if not promoted.empty:
        fig.add_trace(
            go.Scatter(
                x=promoted["Cycle"], y=promoted["Recall"] * 100,
                mode="markers", name="Model promoted",
                marker=dict(size=16, color="#d62728", symbol="star"),
                hovertemplate="cycle %{x}: new model shipped<extra></extra>",
            )
        )
    fig.update_layout(
        title="Learning across retrain cycles (replayed time)",
        xaxis_title="Cycle (simulated week)", yaxis_title="Percent",
        height=400, yaxis=dict(range=[0, 105]),
        legend=dict(orientation="h", y=1.12, x=0), **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig


def feedback_mix(results_df: pd.DataFrame) -> go.Figure:
    """Confirmed vs false-alarm verdicts per cycle."""
    if results_df.empty:
        return go.Figure().update_layout(title="No feedback", height=320, **LAYOUT)
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=results_df["Cycle"], y=results_df["Confirmed"],
        name="Confirmed", marker_color="#2ca02c",
        hovertemplate="cycle %{x}<br>%{y} confirmed<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        x=results_df["Cycle"], y=results_df["False alarms"],
        name="False alarm", marker_color="#d62728",
        hovertemplate="cycle %{x}<br>%{y} false alarms<extra></extra>",
    ))
    fig.update_layout(
        title="Technician feedback per cycle", barmode="stack", height=320,
        xaxis_title="Cycle", yaxis_title="Verdicts",
        legend=dict(orientation="h", y=1.14, x=0), **LAYOUT,
    )
    fig.update_yaxes(gridcolor=GRID)
    return fig


def drift_chart(results_df: pd.DataFrame) -> go.Figure:
    """Maximum PSI per cycle against the retrain thresholds."""
    if results_df.empty:
        return go.Figure().update_layout(title="No drift history", height=300, **LAYOUT)
    fig = go.Figure(
        go.Scatter(
            x=results_df["Cycle"], y=results_df["Max PSI"],
            mode="lines+markers", line=dict(color="#ff7f0e", width=3),
            marker=dict(size=9), name="Max PSI",
            hovertemplate="cycle %{x}<br>PSI %{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0.10, line=dict(color=NEUTRAL, dash="dot"),
                  annotation_text="0.10 — monitor", annotation_position="right")
    fig.add_hline(y=0.25, line=dict(color="#d62728", dash="dash"),
                  annotation_text="0.25 — retrain", annotation_position="right")
    fig.update_layout(
        title="Data drift (Population Stability Index)",
        xaxis_title="Cycle", yaxis_title="Max PSI across features",
        height=320, showlegend=False, **LAYOUT,
    )
    fig.update_xaxes(gridcolor=GRID)
    fig.update_yaxes(gridcolor=GRID)
    return fig
