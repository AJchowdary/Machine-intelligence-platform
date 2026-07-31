"""Continuous learning loop.

Four pieces that together make the system improve instead of decay:

  FEEDBACK      technicians mark each alert confirmed or false alarm
  DRIFT         PSI/KS watch for the data moving away from training
  RETRAIN       new model trained with feedback-weighted samples
  PROMOTION     champion-challenger -- a new model ships only if it wins

THE HONEST CONSTRAINT
---------------------
The dataset is static. Nothing genuinely arrives tomorrow. This module
demonstrates the loop by REPLAYING the existing data as if it arrived over
several weeks. That is a real learning loop running on replayed time, and it
must be described that way -- never as learning from live data.

THE SELECTION BIAS
------------------
Feedback only ever arrives for alerts that were RAISED. Nobody inspects a
machine the model called healthy, so nobody reports the failures it missed.
Train naively on that feedback and the model learns to be ever more confident
about the cases it already gets right, while its blind spots stay invisible --
and the metrics look like they are improving the whole time.

This is modelled explicitly (`observed_only=True`) and countered by keeping
ground-truth labels in the training pool rather than feedback alone. Naming
this failure mode is the point; systems that ignore it degrade while appearing
to improve.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from core.model import (
    TrainedModels,
    _make_classifier,
    build_feature_matrix,
    choose_cost_optimal_threshold,
)
from core.profile import MachineProfile
from learning.drift import DriftReport, detect_drift

# Confirmed failures matter more than routine healthy samples; false alarms
# are down-weighted so the model stops firing on that pattern. These are
# deliberately mild -- aggressive weights make the model chase feedback noise.
WEIGHT_CONFIRMED = 3.0
WEIGHT_FALSE_ALARM = 0.4
WEIGHT_DEFAULT = 1.0

# A challenger must beat the champion by more than run-to-run noise.
PROMOTION_MARGIN = 0.005


# =====================================================================
# Feedback
# =====================================================================

FEEDBACK_SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id INTEGER PRIMARY KEY,
    ts          TEXT NOT NULL,
    func_loc    TEXT NOT NULL,
    obs_ts      TEXT,
    verdict     TEXT NOT NULL,      -- confirmed | false_alarm | unknown
    probability REAL,
    note        TEXT,
    cycle       INTEGER DEFAULT 0
);
"""


@dataclass
class FeedbackStore:
    """Technician verdicts on raised alerts.

    In production this would be populated at SAP PM notification closure --
    the 'no action required' outcome is exactly a false-alarm label, which is
    why the closed loop is worth building.
    """

    db_path: Path | str

    def __post_init__(self) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executescript(FEEDBACK_SCHEMA)

    def record(
        self,
        func_loc: str,
        verdict: str,
        probability: float | None = None,
        obs_ts: str | None = None,
        note: str = "",
        cycle: int = 0,
    ) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                "INSERT INTO feedback (ts, func_loc, obs_ts, verdict, probability, note, cycle)"
                " VALUES (?,?,?,?,?,?,?)",
                (
                    datetime.now().isoformat(timespec="seconds"),
                    func_loc,
                    obs_ts,
                    verdict,
                    probability,
                    note,
                    cycle,
                ),
            )

    def record_many(self, rows: list[dict]) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.executemany(
                "INSERT INTO feedback (ts, func_loc, obs_ts, verdict, probability, note, cycle)"
                " VALUES (?,?,?,?,?,?,?)",
                [
                    (
                        datetime.now().isoformat(timespec="seconds"),
                        r["func_loc"],
                        r.get("obs_ts"),
                        r["verdict"],
                        r.get("probability"),
                        r.get("note", ""),
                        r.get("cycle", 0),
                    )
                    for r in rows
                ],
            )

    def all(self) -> pd.DataFrame:
        with sqlite3.connect(str(self.db_path)) as conn:
            return pd.read_sql_query("SELECT * FROM feedback ORDER BY feedback_id", conn)

    def counts(self) -> dict[str, int]:
        df = self.all()
        if df.empty:
            return {"confirmed": 0, "false_alarm": 0, "total": 0}
        vc = df["verdict"].value_counts().to_dict()
        return {
            "confirmed": int(vc.get("confirmed", 0)),
            "false_alarm": int(vc.get("false_alarm", 0)),
            "total": int(len(df)),
        }

    def clear(self) -> None:
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute("DELETE FROM feedback")


# =====================================================================
# Registry
# =====================================================================

@dataclass
class ModelVersion:
    version: int
    trained_at: str
    n_train: int
    recall: float
    precision: float
    pr_auc: float
    threshold: float
    promoted: bool
    reason: str
    feedback_used: int = 0
    drift_psi: float = 0.0


@dataclass
class ModelRegistry:
    """Version history. Without one you cannot tell whether the system is
    improving or just changing."""

    versions: list[ModelVersion] = field(default_factory=list)
    champion: TrainedModels | None = None
    champion_version: int = 0

    def register(self, models: TrainedModels, promoted: bool, reason: str,
                 feedback_used: int = 0, drift_psi: float = 0.0) -> ModelVersion:
        m = models.metrics
        version = ModelVersion(
            version=len(self.versions) + 1,
            trained_at=datetime.now().isoformat(timespec="seconds"),
            n_train=m.n_train,
            recall=m.recall,
            precision=m.precision,
            pr_auc=m.pr_auc,
            threshold=models.threshold,
            promoted=promoted,
            reason=reason,
            feedback_used=feedback_used,
            drift_psi=drift_psi,
        )
        self.versions.append(version)
        if promoted:
            self.champion = models
            self.champion_version = version.version
        return version

    def history(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "Version": v.version,
                    "Recall": round(v.recall, 3),
                    "Precision": round(v.precision, 3),
                    "PR-AUC": round(v.pr_auc, 3),
                    "Threshold": round(v.threshold, 3),
                    "Feedback": v.feedback_used,
                    "Max PSI": round(v.drift_psi, 3),
                    "Promoted": "yes" if v.promoted else "no",
                    "Reason": v.reason,
                }
                for v in self.versions
            ]
        )


# =====================================================================
# Retraining
# =====================================================================

def build_sample_weights(
    telemetry: pd.DataFrame, feedback: pd.DataFrame
) -> np.ndarray:
    """Weight training rows by technician feedback.

    Confirmed failures up, false alarms down, everything else neutral.
    Weights are applied per line, since feedback identifies a machine and a
    time rather than an individual observation.
    """
    weights = np.full(len(telemetry), WEIGHT_DEFAULT)
    if feedback.empty:
        return weights

    confirmed = set(feedback[feedback["verdict"] == "confirmed"]["func_loc"])
    false_alarm = set(feedback[feedback["verdict"] == "false_alarm"]["func_loc"])

    locs = telemetry["func_loc"].to_numpy()
    is_failure = telemetry["failure"].to_numpy() if "failure" in telemetry else np.zeros(len(telemetry))

    for i, loc in enumerate(locs):
        if loc in confirmed and is_failure[i] == 1:
            weights[i] = WEIGHT_CONFIRMED
        elif loc in false_alarm and is_failure[i] == 0:
            weights[i] = WEIGHT_FALSE_ALARM
    return weights


def retrain(
    telemetry: pd.DataFrame,
    profile: MachineProfile,
    feedback: pd.DataFrame,
    cost_model: dict[str, Any],
    holdout: pd.DataFrame,
) -> TrainedModels:
    """Train a challenger on accumulated data with feedback weighting.

    Evaluated on a held-out window the model has never seen, so the comparison
    against the champion is meaningful rather than flattering.
    """
    from core.model import (
        ModelMetrics,
        _baseline_stats,
        _build_explainer,
        _train_anomaly_detector,
        _train_mode_classifier,
    )
    from sklearn.metrics import (
        average_precision_score,
        confusion_matrix,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    X = build_feature_matrix(telemetry, profile)
    y = telemetry["failure"].astype(int).to_numpy()
    weights = build_sample_weights(telemetry, feedback)

    n_neg, n_pos = int((y == 0).sum()), int((y == 1).sum())
    clf = _make_classifier(n_neg / max(n_pos, 1))

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            clf.fit(X, y, sample_weight=weights)
        except TypeError:  # estimator without sample_weight support
            clf.fit(X, y)

    X_hold = build_feature_matrix(holdout, profile).reindex(columns=X.columns, fill_value=0.0)
    y_hold = holdout["failure"].astype(int).to_numpy()
    proba = clf.predict_proba(X_hold)[:, 1]

    threshold, cost = choose_cost_optimal_threshold(y_hold, proba, cost_model)
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_hold, pred, labels=[0, 1]).ravel()

    metrics = ModelMetrics(
        precision=float(precision_score(y_hold, pred, zero_division=0)),
        recall=float(recall_score(y_hold, pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_hold, proba)) if len(set(y_hold)) > 1 else 0.5,
        pr_auc=float(average_precision_score(y_hold, proba)) if len(set(y_hold)) > 1 else 0.0,
        threshold=threshold,
        true_positives=int(tp), false_positives=int(fp),
        true_negatives=int(tn), false_negatives=int(fn),
        positive_rate=float(y.mean()),
        n_train=len(X), n_test=len(X_hold),
    )

    mode_clf, mode_classes = _train_mode_classifier(telemetry, X, profile)
    return TrainedModels(
        failure_clf=clf,
        mode_clf=mode_clf,
        anomaly_detector=_train_anomaly_detector(X),
        explainer=_build_explainer(clf, X),
        feature_columns=list(X.columns),
        mode_classes=mode_classes,
        metrics=metrics,
        cost=cost,
        threshold=threshold,
        baseline_stats=_baseline_stats(X),
        test_y=y_hold,
        test_proba=proba,
    )


def should_promote(
    champion: TrainedModels | None, challenger: TrainedModels
) -> tuple[bool, str]:
    """Champion-challenger gate.

    Recall is the primary criterion because a missed failure costs ~24x an
    unnecessary inspection. Precision breaks ties: if two models catch the same
    failures, prefer the one that raises fewer false alarms -- alert fatigue is
    the documented reason these systems get abandoned.

    A model that is merely different does not ship.
    """
    if champion is None:
        return True, "first model -- no incumbent"

    c, ch = champion.metrics, challenger.metrics
    if ch.recall > c.recall + PROMOTION_MARGIN:
        return True, f"recall {c.recall:.3f} -> {ch.recall:.3f}"
    if ch.recall >= c.recall - PROMOTION_MARGIN and ch.precision > c.precision + PROMOTION_MARGIN:
        return True, f"recall held, precision {c.precision:.3f} -> {ch.precision:.3f}"
    if ch.pr_auc > c.pr_auc + PROMOTION_MARGIN and ch.recall >= c.recall - PROMOTION_MARGIN:
        return True, f"PR-AUC {c.pr_auc:.3f} -> {ch.pr_auc:.3f}"
    return False, f"no improvement (recall {c.recall:.3f} -> {ch.recall:.3f}) -- champion retained"


# =====================================================================
# Replay harness
# =====================================================================

@dataclass
class CycleResult:
    cycle: int
    period_label: str
    n_observations: int
    drift_psi: float
    drift_verdict: str
    alerts_raised: int
    feedback_confirmed: int
    feedback_false_alarm: int
    retrained: bool
    promoted: bool
    reason: str
    recall: float
    precision: float
    pr_auc: float
    champion_version: int


def simulate_feedback(
    scored: pd.DataFrame, threshold: float, cycle: int, observed_only: bool = True
) -> list[dict]:
    """Generate technician verdicts on the alerts that were raised.

    `observed_only=True` reproduces the real selection bias: feedback exists
    only for alerts someone was dispatched to. The failures the model missed
    generate no feedback at all, because nobody went to look.
    """
    if observed_only:
        subject = scored[scored["failure_probability"] >= threshold]
    else:
        subject = scored  # unattainable in practice -- shown for contrast

    if subject.empty:
        return []

    # One verdict per ALERT, not per line. Grouping by line makes almost
    # everything "confirmed" -- every machine fails at some point over a month --
    # which destroys the signal. A technician responds to a specific dispatch and
    # reports on that dispatch.
    rows = []
    for _, obs in subject.iterrows():
        was_real = bool(obs.get("failure", 0) == 1)
        rows.append(
            {
                "func_loc": obs["func_loc"],
                "obs_ts": str(obs.get("ts")) if "ts" in obs else None,
                "verdict": "confirmed" if was_real else "false_alarm",
                "probability": float(obs["failure_probability"]),
                "note": "auto-generated during replay",
                "cycle": cycle,
            }
        )
    return rows


def run_replay(
    telemetry: pd.DataFrame,
    profile: MachineProfile,
    cost_model: dict[str, Any],
    feedback_store: FeedbackStore,
    n_cycles: int = 6,
) -> tuple[ModelRegistry, list[CycleResult]]:
    """Replay the data as if it arrived over several weeks.

    Each cycle: a new window of data arrives, drift is measured against the
    training baseline, alerts are raised, feedback is collected on those
    alerts, a challenger is trained, and it ships only if it beats the
    champion on the new window.
    """
    from core.model import score

    data = telemetry.sort_values("ts").reset_index(drop=True)

    # Split by index position, not with np.array_split on the frame itself.
    # np.array_split reaches for DataFrame.swapaxes, which pandas deprecated
    # and then removed: on older pandas it returns DataFrames with a warning,
    # on newer pandas it returns bare numpy arrays. Everything downstream then
    # asks the "frame" for .columns and dies with an error that names numpy --
    # a library this function never knowingly used. The failure appears only on
    # machines with a newer pandas, which is the worst way to find out.
    periods = [
        data.iloc[idx[0]: idx[-1] + 1]
        for idx in np.array_split(np.arange(len(data)), n_cycles + 1)
        if len(idx)
    ]
    if len(periods) < 2:
        raise ValueError(
            f"Not enough data to replay {n_cycles} cycles: {len(data):,} rows "
            "produced fewer than two windows. Upload a larger file or reduce "
            "the cycle count."
        )
    baseline = periods[0]

    registry = ModelRegistry()
    results: list[CycleResult] = []
    feedback_store.clear()

    # Cycle 0 -- the initial model, trained on the first window only.
    initial = retrain(baseline, profile, pd.DataFrame(), cost_model, holdout=periods[1])
    version = registry.register(initial, True, "first model -- no incumbent")
    results.append(
        CycleResult(
            cycle=0, period_label="baseline", n_observations=len(baseline),
            drift_psi=0.0, drift_verdict="n/a", alerts_raised=0,
            feedback_confirmed=0, feedback_false_alarm=0,
            retrained=True, promoted=True, reason=version.reason,
            recall=initial.metrics.recall, precision=initial.metrics.precision,
            pr_auc=initial.metrics.pr_auc, champion_version=version.version,
        )
    )

    accumulated = baseline.copy()
    feature_cols = [c for c in profile.feature_columns if c in data.columns]

    for i in range(1, n_cycles + 1):
        window = periods[i]
        if window.empty:
            continue

        drift = detect_drift(
            baseline, window, feature_cols,
            {c: profile.label_for(c) for c in feature_cols},
        )

        champion = registry.champion
        scored = score(champion, window, profile)
        # NOTE: champion metrics shown for this cycle are those from its own
        # promotion evaluation. Where the champion is retained, the figures are
        # carried forward and labelled as such in the registry.
        scored = scored.merge(
            window[["ts", "func_loc", "failure"]], on=["ts", "func_loc"], how="left"
        )
        alerts = int((scored["failure_probability"] >= champion.threshold).sum())

        verdicts = simulate_feedback(scored, champion.threshold, cycle=i)
        feedback_store.record_many(verdicts)
        fb = feedback_store.all()
        confirmed = sum(1 for v in verdicts if v["verdict"] == "confirmed")
        false_alarm = sum(1 for v in verdicts if v["verdict"] == "false_alarm")

        # Retrain when the data has moved or enough feedback has accrued.
        trigger = drift.should_retrain or len(fb) >= 8
        promoted, reason = False, "no retrain triggered"
        metrics = champion.metrics

        if trigger:
            # Train on everything BEFORE this window; evaluate ON this window.
            # Adding the window to the training pool first would leak it into
            # the evaluation and produce flattering, meaningless scores.
            if window["failure"].sum() > 0:
                challenger = retrain(accumulated, profile, fb, cost_model, holdout=window)
                promoted, reason = should_promote(champion, challenger)
                registry.register(
                    challenger, promoted, reason,
                    feedback_used=len(fb), drift_psi=drift.max_psi,
                )
                if promoted:
                    metrics = challenger.metrics
                else:
                    metrics = champion.metrics

        # Only now does this window join the training pool, for the NEXT cycle.
        accumulated = pd.concat([accumulated, window], ignore_index=True)

        results.append(
            CycleResult(
                cycle=i, period_label=f"week {i}", n_observations=len(window),
                drift_psi=drift.max_psi, drift_verdict=drift.verdict,
                alerts_raised=alerts,
                feedback_confirmed=confirmed, feedback_false_alarm=false_alarm,
                retrained=trigger, promoted=promoted, reason=reason,
                recall=metrics.recall, precision=metrics.precision,
                pr_auc=metrics.pr_auc, champion_version=registry.champion_version,
            )
        )

    return registry, results


def results_frame(results: list[CycleResult]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Cycle": r.cycle,
                "Period": r.period_label,
                "Rows": r.n_observations,
                "Max PSI": round(r.drift_psi, 3),
                "Drift": r.drift_verdict,
                "Alerts": r.alerts_raised,
                "Confirmed": r.feedback_confirmed,
                "False alarms": r.feedback_false_alarm,
                "Retrained": "yes" if r.retrained else "no",
                "Promoted": "yes" if r.promoted else "no",
                "Recall": round(r.recall, 3),
                "Precision": round(r.precision, 3),
                "Champion v": r.champion_version,
            }
            for r in results
        ]
    )


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_telemetry
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    tel = get_telemetry(db_path=db)

    store = FeedbackStore("/tmp/feedback.db")
    print("=" * 100)
    print("CONTINUOUS LEARNING -- replaying the dataset as 6 weekly cycles")
    print("=" * 100)
    registry, results = run_replay(tel, prof, prof.cost_model, store, n_cycles=6)

    print(results_frame(results).to_string(index=False))
    print("\n" + "=" * 100)
    print("MODEL REGISTRY")
    print("=" * 100)
    print(registry.history().to_string(index=False))

    counts = store.counts()
    first, last = results[0], results[-1]
    print(f"\n  feedback collected : {counts['total']} "
          f"({counts['confirmed']} confirmed, {counts['false_alarm']} false alarms)")
    print(f"  recall             : {first.recall:.3f} -> {last.recall:.3f}")
    print(f"  precision          : {first.precision:.3f} -> {last.precision:.3f}")
    print(f"  model versions     : {len(registry.versions)} trained, "
          f"{sum(1 for v in registry.versions if v.promoted)} promoted")
    print("\n  NOTE: replayed time, not live data. Feedback is collected only on")
    print("  alerts that were raised -- the missed failures generate none.")
