"""Model training and scoring.

Three models, all trained on the same feature matrix:

  1. Binary failure classifier    -- will this operating state produce a failure?
  2. Failure-mode classifier      -- which component is implicated?
  3. Isolation Forest             -- is this state abnormal at all? (unsupervised)

Two decisions here matter more than the algorithm choice:

CLASS IMBALANCE. Failures are ~3-5% of observations. A model predicting "no
failure" every time scores ~96% accuracy and is worthless. Accuracy is never
reported. The classifier is weighted, and evaluated on precision, recall,
ROC-AUC and PR-AUC.

THRESHOLD SELECTION. The default 0.5 cutoff is arbitrary and wrong here. The
threshold is chosen to minimise expected cost, given that missing a failure
costs ~24x more than an unnecessary inspection. That arithmetic -- not
intuition -- is what justifies tuning for recall.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from core.profile import MachineProfile

# XGBoost is preferred and is what production would use. scikit-learn's
# histogram gradient boosting is the same algorithm family and is substituted
# when XGBoost is unavailable, so the pipeline never hard-fails.
#
# Catching Exception rather than ImportError is deliberate and load-bearing:
# on macOS, `pip install xgboost` succeeds but importing it raises
# XGBoostError if the OpenMP runtime (libomp.dylib) is absent. An ImportError
# guard installs cleanly and then crashes at run time -- which is exactly the
# kind of failure that surfaces mid-demo.
from sklearn.ensemble import HistGradientBoostingClassifier

XGBOOST_ERROR: str | None = None
try:
    from xgboost import XGBClassifier

    HAS_XGBOOST = True
except Exception as exc:  # noqa: BLE001 -- see note above
    XGBOOST_ERROR = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
    HAS_XGBOOST = False

try:
    import shap

    HAS_SHAP = True
except Exception:  # noqa: BLE001 -- same reasoning
    HAS_SHAP = False


MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
RANDOM_STATE = 42
TEST_SIZE = 0.25


@dataclass
class ModelMetrics:
    """Honest metrics for an imbalanced problem. Accuracy is deliberately absent."""

    precision: float
    recall: float
    roc_auc: float
    pr_auc: float
    threshold: float
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    positive_rate: float
    n_train: int
    n_test: int

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else 0.0

    @property
    def baseline_accuracy(self) -> float:
        """What 'always predict no failure' would score. Quoted only to
        demonstrate why accuracy is a useless metric here."""
        return 1.0 - self.positive_rate

    @property
    def lift_over_base(self) -> float:
        """PR-AUC relative to the base rate.

        A random model scores PR-AUC equal to the positive rate. Lift near 1.0
        therefore means NO predictive power, no matter how good recall looks --
        recall alone can be driven to 1.0 by alerting on everything.
        """
        if self.positive_rate <= 0:
            return 0.0
        return self.pr_auc / self.positive_rate

    @property
    def has_signal(self) -> bool:
        """Is this model meaningfully better than guessing?

        The threshold is deliberately conservative. On an arbitrary uploaded
        dataset the honest answer is often 'these sensors do not predict this
        outcome', and saying so is far better than prescribing maintenance from
        noise. This is the single most important guard in the universal
        pipeline.
        """
        return self.lift_over_base >= 2.0 and self.pr_auc >= 0.15

    @property
    def signal_verdict(self) -> str:
        if self.positive_rate <= 0:
            return "unsupervised — no labels to learn from"
        if self.has_signal:
            return f"usable signal ({self.lift_over_base:.1f}x the base rate)"
        return (
            f"NO USABLE SIGNAL — PR-AUC {self.pr_auc:.3f} against a base rate of "
            f"{self.positive_rate:.3f} ({self.lift_over_base:.1f}x). These sensors "
            f"do not predict this outcome."
        )

    def summary(self) -> str:
        return (
            f"precision {self.precision:.3f} | recall {self.recall:.3f} | "
            f"ROC-AUC {self.roc_auc:.3f} | PR-AUC {self.pr_auc:.3f} "
            f"@ threshold {self.threshold:.3f}"
        )

    def as_dict(self) -> dict[str, float | int]:
        d = self.__dict__.copy()
        d["f1"] = self.f1
        return d


@dataclass
class CostAnalysis:
    """Threshold economics -- the bridge from probability to decision."""

    threshold: float
    break_even_risk: float
    expected_cost: float
    cost_at_default_threshold: float
    savings_vs_default: float
    alerts_per_week: float
    missed_failures: int
    false_alarms: int

    def summary(self) -> str:
        return (
            f"threshold {self.threshold:.3f} (break-even {self.break_even_risk:.1%}) -- "
            f"{self.alerts_per_week:.0f} alerts/week, {self.missed_failures} missed, "
            f"{self.false_alarms} false alarms"
        )


@dataclass
class TrainedModels:
    failure_clf: Any
    mode_clf: Any | None
    anomaly_detector: Any
    explainer: Any | None
    feature_columns: list[str]
    mode_classes: list[str]
    metrics: ModelMetrics
    cost: CostAnalysis
    threshold: float
    baseline_stats: dict[str, dict[str, float]] = field(default_factory=dict)
    algorithm: str = "xgboost"
    # Held-out labels and scores. The alert-budget curve MUST be built from
    # these, not from data the model has seen -- otherwise the curve's optimum
    # disagrees with the operating threshold and the demo contradicts itself.
    test_y: np.ndarray | None = None
    test_proba: np.ndarray | None = None

    def save(self, directory: Path | str = MODEL_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "models.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(directory: Path | str = MODEL_DIR) -> "TrainedModels":
        return joblib.load(Path(directory) / "models.joblib")


# =====================================================================
# Feature matrix
# =====================================================================

def build_feature_matrix(df: pd.DataFrame, profile: MachineProfile) -> pd.DataFrame:
    """Assemble model inputs.

    Critically: the per-mode flag columns (twf/hdf/pwf/osf/rnf) are NEVER
    features. They encode the answer. Including them would produce a model
    with perfect scores and zero value -- the classic leakage mistake.
    """
    cols = [c for c in profile.feature_columns if c in df.columns]
    X = df[cols].copy()

    # Product grade is categorical and genuinely predictive (it sets the
    # overstrain limit), so it is one-hot encoded rather than dropped.
    if "product_grade" in df.columns:
        dummies = pd.get_dummies(df["product_grade"], prefix="grade")
        X = pd.concat([X, dummies], axis=1)

    return X.astype(float)


# =====================================================================
# Threshold economics
# =====================================================================

def choose_cost_optimal_threshold(
    y_true: np.ndarray, y_proba: np.ndarray, cost_model: dict[str, Any]
) -> tuple[float, CostAnalysis]:
    """Pick the decision threshold that minimises expected cost.

    A false negative costs an unplanned failure. A false positive costs one
    unnecessary inspection. With a 24:1 ratio, the optimal threshold sits far
    below 0.5 -- which is the quantitative justification for accepting more
    false alarms in exchange for catching more failures.
    """
    service = float(cost_model.get("planned_service_usd", 500))
    failure = float(cost_model.get("unplanned_failure_usd", 12000))
    downtime_rate = float(cost_model.get("downtime_rate_usd_per_hour", 3000))
    repair_hours = float(cost_model.get("mean_repair_hours", 4))

    # Full cost of a missed failure: the repair plus the production lost.
    miss_cost = failure + downtime_rate * repair_hours
    break_even = service / miss_cost

    candidates = np.unique(np.round(y_proba, 4))
    candidates = candidates[(candidates > 0.001) & (candidates < 0.999)]
    if len(candidates) == 0:
        candidates = np.array([0.5])

    best_threshold, best_cost = 0.5, float("inf")
    for t in candidates:
        pred = (y_proba >= t).astype(int)
        fn = int(((y_true == 1) & (pred == 0)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        cost = fn * miss_cost + fp * service
        if cost < best_cost:
            best_threshold, best_cost = float(t), float(cost)

    pred_default = (y_proba >= 0.5).astype(int)
    fn_d = int(((y_true == 1) & (pred_default == 0)).sum())
    fp_d = int(((y_true == 0) & (pred_default == 1)).sum())
    cost_default = fn_d * miss_cost + fp_d * service

    pred_best = (y_proba >= best_threshold).astype(int)
    analysis = CostAnalysis(
        threshold=best_threshold,
        break_even_risk=break_even,
        expected_cost=best_cost,
        cost_at_default_threshold=cost_default,
        savings_vs_default=cost_default - best_cost,
        alerts_per_week=float(pred_best.sum()),  # rescaled by caller against span
        missed_failures=int(((y_true == 1) & (pred_best == 0)).sum()),
        false_alarms=int(((y_true == 0) & (pred_best == 1)).sum()),
    )
    return best_threshold, analysis


def alert_budget_curve(
    y_true: np.ndarray, y_proba: np.ndarray, span_hours: float, cost_model: dict[str, Any]
) -> pd.DataFrame:
    """Precision / recall / alert-volume across every threshold.

    This powers the alert-budget control: it lets someone see, live, that
    catching one more failure costs N more false dispatches. Alert fatigue is
    the documented top cause of predictive maintenance programmes being
    abandoned, so making the tradeoff explicit and adjustable is the point.
    """
    service = float(cost_model.get("planned_service_usd", 500))
    failure = float(cost_model.get("unplanned_failure_usd", 12000))
    downtime_rate = float(cost_model.get("downtime_rate_usd_per_hour", 3000))
    repair_hours = float(cost_model.get("mean_repair_hours", 4))
    miss_cost = failure + downtime_rate * repair_hours

    weeks = max(span_hours / 168.0, 1e-9)
    rows = []
    for t in np.arange(0.02, 0.96, 0.02):
        pred = (y_proba >= t).astype(int)
        tp = int(((y_true == 1) & (pred == 1)).sum())
        fp = int(((y_true == 0) & (pred == 1)).sum())
        fn = int(((y_true == 1) & (pred == 0)).sum())
        alerts = tp + fp
        rows.append(
            {
                "threshold": round(float(t), 2),
                "alerts": alerts,
                "alerts_per_week": alerts / weeks,
                "precision": tp / alerts if alerts else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
                "missed_failures": fn,
                "false_alarms": fp,
                "expected_cost": fn * miss_cost + fp * service,
            }
        )
    return pd.DataFrame(rows)


# =====================================================================
# Training
# =====================================================================

def _make_classifier(scale_pos_weight: float):
    if HAS_XGBOOST:
        return XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.08,
            subsample=0.9,
            colsample_bytree=0.9,
            # The imbalance correction. Without this the model learns to
            # predict the majority class and reports a flattering accuracy.
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
    return HistGradientBoostingClassifier(
        max_iter=300,
        max_depth=5,
        learning_rate=0.08,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )


def train(
    telemetry: pd.DataFrame,
    profile: MachineProfile,
    span_hours: float = 836.0,
    cost_model: dict[str, Any] | None = None,
) -> TrainedModels:
    """Train all three models and select the operating threshold."""
    cost_model = cost_model or profile.cost_model

    X = build_feature_matrix(telemetry, profile)
    y = telemetry["failure"].astype(int).to_numpy()

    # No positive labels -> unsupervised. Isolation Forest needs none, so the
    # system still finds abnormal machines; it simply cannot say what will fail
    # or what it will cost.
    if y.sum() == 0:
        return _train_unsupervised(X, profile)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )

    n_neg, n_pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = n_neg / max(n_pos, 1)

    clf = _make_classifier(scale_pos_weight)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_train, y_train)

    proba = clf.predict_proba(X_test)[:, 1]
    threshold, cost = choose_cost_optimal_threshold(y_test, proba, cost_model)

    # Rescale alert volume from the test split to the full fleet-week.
    test_span_weeks = max(span_hours / 168.0, 1e-9) * TEST_SIZE
    cost.alerts_per_week = (cost.false_alarms + (y_test.sum() - cost.missed_failures)) / test_span_weeks

    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()

    metrics = ModelMetrics(
        precision=float(precision_score(y_test, pred, zero_division=0)),
        recall=float(recall_score(y_test, pred, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, proba)),
        pr_auc=float(average_precision_score(y_test, proba)),
        threshold=threshold,
        true_positives=int(tp),
        false_positives=int(fp),
        true_negatives=int(tn),
        false_negatives=int(fn),
        positive_rate=float(y.mean()),
        n_train=len(X_train),
        n_test=len(X_test),
    )

    mode_clf, mode_classes = _train_mode_classifier(telemetry, X, profile)
    anomaly = _train_anomaly_detector(X_train)
    explainer = _build_explainer(clf, X_train)
    baseline_stats = _baseline_stats(X)

    return TrainedModels(
        failure_clf=clf,
        mode_clf=mode_clf,
        anomaly_detector=anomaly,
        explainer=explainer,
        feature_columns=list(X.columns),
        mode_classes=mode_classes,
        metrics=metrics,
        cost=cost,
        threshold=threshold,
        baseline_stats=baseline_stats,
        algorithm="xgboost" if HAS_XGBOOST else "sklearn-hgb",
        test_y=y_test,
        test_proba=proba,
    )


def _train_unsupervised(X: pd.DataFrame, profile: MachineProfile) -> TrainedModels:
    """Anomaly detection only -- the mode for data with no failure history."""
    detector = _train_anomaly_detector(X)
    metrics = ModelMetrics(
        precision=0.0, recall=0.0, roc_auc=0.0, pr_auc=0.0, threshold=1.0,
        true_positives=0, false_positives=0, true_negatives=0, false_negatives=0,
        positive_rate=0.0, n_train=len(X), n_test=0,
    )
    cost = CostAnalysis(
        threshold=1.0, break_even_risk=0.0, expected_cost=0.0,
        cost_at_default_threshold=0.0, savings_vs_default=0.0,
        alerts_per_week=0.0, missed_failures=0, false_alarms=0,
    )
    return TrainedModels(
        failure_clf=None,
        mode_clf=None,
        anomaly_detector=detector,
        explainer=None,
        feature_columns=list(X.columns),
        mode_classes=[],
        metrics=metrics,
        cost=cost,
        threshold=1.0,          # nothing can exceed it -> no false prescriptions
        baseline_stats=_baseline_stats(X),
        algorithm="isolation-forest (unsupervised)",
    )


def _train_mode_classifier(
    telemetry: pd.DataFrame, X: pd.DataFrame, profile: MachineProfile
) -> tuple[Any | None, list[str]]:
    """Which failure mode -- trained only on failing observations.

    Restricting to failures is deliberate: the question "which component"
    only arises once "will it fail" is answered yes. Training on everything
    would drown the signal in 95% healthy rows.
    """
    mode_cols = [m.id.lower() for m in profile.failure_modes if m.id.lower() in telemetry.columns]
    if not mode_cols:
        return None, []

    failing = telemetry["failure"] == 1
    if failing.sum() < 40:
        return None, []

    sub = telemetry.loc[failing, mode_cols]
    # Overlapping modes: take the first flag set. Documented simplification.
    labels = sub.idxmax(axis=1).str.upper()
    classes = sorted(labels.unique())
    if len(classes) < 2:
        return None, []

    X_fail = X.loc[failing]
    code_map = {c: i for i, c in enumerate(classes)}
    y_mode = labels.map(code_map).to_numpy()

    clf = _make_classifier(1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf.fit(X_fail, y_mode)
    return clf, classes


def _train_anomaly_detector(X_train: pd.DataFrame) -> IsolationForest:
    """Unsupervised abnormality.

    Matters because it needs no labels. In a plant with no failure history --
    the common real starting point -- this is the only thing that works on
    day one.
    """
    detector = IsolationForest(
        n_estimators=200, contamination=0.05, random_state=RANDOM_STATE, n_jobs=-1
    )
    detector.fit(X_train)
    return detector


def _build_explainer(clf, X_train: pd.DataFrame):
    if not HAS_SHAP:
        return None
    try:
        return shap.TreeExplainer(clf)
    except Exception:  # pragma: no cover
        return None


def _baseline_stats(X: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Training-set distribution, stored for drift detection later."""
    return {
        col: {
            "mean": float(X[col].mean()),
            "std": float(X[col].std()),
            "p05": float(X[col].quantile(0.05)),
            "p50": float(X[col].quantile(0.50)),
            "p95": float(X[col].quantile(0.95)),
        }
        for col in X.columns
    }


# =====================================================================
# Scoring
# =====================================================================

def score(models: TrainedModels, telemetry: pd.DataFrame, profile: MachineProfile) -> pd.DataFrame:
    """Score observations: failure probability, predicted mode, anomaly flag."""
    X = build_feature_matrix(telemetry, profile)
    X = X.reindex(columns=models.feature_columns, fill_value=0.0)

    out = telemetry[["ts", "func_loc"]].copy() if "ts" in telemetry else telemetry[["func_loc"]].copy()
    if models.failure_clf is None:
        # Unsupervised: there is no failure probability. Report zero rather than
        # inventing one from the anomaly score -- an anomaly is not a forecast,
        # and dressing it up as one would be the overclaim this system avoids.
        out["failure_probability"] = 0.0
    else:
        out["failure_probability"] = models.failure_clf.predict_proba(X)[:, 1]
    out["predicted_failure"] = (out["failure_probability"] >= models.threshold).astype(int)

    # Isolation Forest: negative score_samples = more anomalous.
    raw = models.anomaly_detector.score_samples(X)
    out["anomaly_score"] = -raw
    out["is_anomaly"] = (models.anomaly_detector.predict(X) == -1).astype(int)

    if models.mode_clf is not None and models.mode_classes:
        idx = models.mode_clf.predict(X)
        out["predicted_mode"] = [models.mode_classes[int(i)] for i in idx]
    else:
        out["predicted_mode"] = None

    tiers = [profile.risk_tier(p) for p in out["failure_probability"]]
    out["risk_tier"] = [t.id for t in tiers]
    out["risk_label"] = [t.label for t in tiers]
    return out


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from core.db import get_telemetry
    from core.profile import load_profile

    db = sys.argv[1] if len(sys.argv) > 1 else "/tmp/plant.db"
    prof = load_profile()
    tel = get_telemetry(db_path=db)

    print("=" * 76)
    print(f"TRAINING  (xgboost={HAS_XGBOOST}, shap={HAS_SHAP})")
    print("=" * 76)
    m = train(tel, prof)

    print(f"  algorithm       : {m.algorithm}")
    print(f"  features        : {len(m.feature_columns)}  {m.feature_columns}")
    print(f"  train/test      : {m.metrics.n_train:,} / {m.metrics.n_test:,}")
    print()
    print("  METRICS (accuracy deliberately not reported)")
    print(f"    precision     : {m.metrics.precision:.3f}")
    print(f"    recall        : {m.metrics.recall:.3f}")
    print(f"    ROC-AUC       : {m.metrics.roc_auc:.3f}")
    print(f"    PR-AUC        : {m.metrics.pr_auc:.3f}")
    print(f"    confusion     : TP={m.metrics.true_positives} FP={m.metrics.false_positives} "
          f"FN={m.metrics.false_negatives} TN={m.metrics.true_negatives}")
    print(f"    'always-no' accuracy would be {m.metrics.baseline_accuracy:.1%} <- why accuracy is useless here")
    print()
    print("  THRESHOLD ECONOMICS")
    print(f"    chosen        : {m.cost.threshold:.3f}  (default 0.5)")
    print(f"    break-even    : {m.cost.break_even_risk:.2%} risk")
    print(f"    cost @ chosen : ${m.cost.expected_cost:,.0f}")
    print(f"    cost @ 0.5    : ${m.cost.cost_at_default_threshold:,.0f}")
    print(f"    saving        : ${m.cost.savings_vs_default:,.0f}")
    print(f"    missed / false: {m.cost.missed_failures} / {m.cost.false_alarms}")
    print()
    print(f"  mode classifier : {m.mode_classes or 'not trained'}")

    scored = score(m, tel, prof)
    print()
    print("  SCORED FLEET")
    print(f"    predicted at risk : {int(scored['predicted_failure'].sum()):,} of {len(scored):,}")
    print(f"    anomalies         : {int(scored['is_anomaly'].sum()):,}")
    print(f"    tier distribution : {scored['risk_tier'].value_counts().to_dict()}")

    path = m.save()
    print(f"\n  saved -> {path}")
