"""
Load a trained model, run predictions, log results, and emit Datadog metrics.

Metrics (DogStatsD → local Datadog Agent):
  - ml.model.accuracy
  - ml.data_drift.score

Datadog REST client is initialized with API/App keys (placeholders if unset).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datadog import initialize, statsd
from scipy.stats import ks_2samp
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Keep in sync with train_model.py
RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"
LOG_PATH = Path(__file__).resolve().parent / "predictions.log"
DRIFT_PLOT_PATH = Path(__file__).resolve().parent / "drift_plot.png"

# Gaussian noise scale for drift simulation (relative to feature scale).
DRIFT_NOISE_STD = 0.35


def setup_datadog() -> None:
    """
    Initialize the Datadog library with API and App keys.

    Keys default to placeholders; override with DD_API_KEY and DD_APP_KEY.
    DogStatsD sends metrics to the Agent (default localhost:8125).
    """
    api_key = os.environ.get("DD_API_KEY", "YOUR_API_KEY")
    app_key = os.environ.get("DD_APP_KEY", "YOUR_APP_KEY")
    initialize(
        api_key=api_key,
        app_key=app_key,
        statsd_host=os.environ.get("DD_AGENT_HOST", "localhost"),
        statsd_port=int(os.environ.get("DD_DOGSTATSD_PORT", "8125")),
    )


def setup_prediction_logger() -> logging.Logger:
    """Configure logging so each prediction line goes to predictions.log."""
    logger = logging.getLogger("ml.predictions")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    handler = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    )
    logger.addHandler(handler)
    return logger


def load_model(path: Path = MODEL_PATH):
    """Load joblib-serialized model; raise clear error if missing."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Model file not found at {path}. Run train_model.py first."
        )
    return joblib.load(path)


def rebuild_test_split(
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.Series]:
    """Rebuild the same stratified hold-out split as training."""
    bunch = load_iris(as_frame=True)
    X = bunch.data
    y = bunch.target
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    return X_test, y_test


def log_predictions(
    logger: logging.Logger,
    y_true: pd.Series,
    y_pred: np.ndarray,
    feature_frame: pd.DataFrame,
) -> None:
    """Append one log line per row (true label, predicted label, feature summary)."""
    for idx, (true_label, pred_label) in enumerate(zip(y_true, y_pred, strict=True)):
        row = feature_frame.iloc[idx]
        logger.info(
            "idx=%s true=%s pred=%s features=%s",
            idx,
            int(true_label),
            int(pred_label),
            row.to_dict(),
        )


def simulate_drifted_features(X_test: pd.DataFrame, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Return a copy of test features with additive Gaussian noise (numpy)."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(loc=0.0, scale=DRIFT_NOISE_STD, size=X_test.shape)
    return X_test + noise


def compute_drift_scores(
    X_reference: pd.DataFrame,
    X_compare: pd.DataFrame,
) -> tuple[list[float], list[float], float]:
    """
    Per-feature two-sample KS test between reference and perturbed data.

    Returns (p_values, ks_statistics, drift_score) where drift_score is
    1 - mean(p_value) so higher values suggest stronger distributional shift.
    """
    p_values: list[float] = []
    statistics: list[float] = []
    for col in X_reference.columns:
        ref = X_reference[col].to_numpy(dtype=float)
        cmp_ = X_compare[col].to_numpy(dtype=float)
        result = ks_2samp(ref, cmp_)
        statistics.append(float(result.statistic))
        p_values.append(float(result.pvalue))
    mean_p = float(np.mean(p_values)) if p_values else 0.0
    drift_score = 1.0 - mean_p
    return p_values, statistics, drift_score


def plot_drift_summary(
    feature_names: list[str],
    p_values: list[float],
    drift_score: float,
    out_path: Path = DRIFT_PLOT_PATH,
    *,
    show_window: bool = True,
) -> None:
    """
    Visualize KS p-values per feature, mean p-value, and aggregate drift score
    (drift_score = 1 - mean(p_value)).
    """
    mean_p = float(np.mean(p_values)) if p_values else 0.0
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    x = np.arange(len(feature_names))
    axes[0].bar(x, p_values, color="steelblue", edgecolor="navy", alpha=0.85)
    axes[0].axhline(
        mean_p,
        color="crimson",
        linestyle="--",
        linewidth=2,
        label=f"mean p-value = {mean_p:.4f}",
    )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(feature_names, rotation=22, ha="right")
    axes[0].set_ylabel("KS two-sample p-value")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Per feature (reference vs noisy test)")
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].barh([0], [drift_score], height=0.45, color="darkorange", edgecolor="black")
    axes[1].set_xlim(0, 1)
    axes[1].set_yticks([0])
    axes[1].set_yticklabels(["drift score"])
    axes[1].set_xlabel("1 − mean(p-value)")
    axes[1].set_title(f"Average drift score = {drift_score:.4f}")

    fig.suptitle(
        "Simulated data drift (Gaussian noise on test features)",
        fontsize=12,
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    if show_window:
        plt.show()
    plt.close(fig)


def run_monitoring_cycle(
    pred_logger: logging.Logger,
    emit_metrics: bool = True,
) -> tuple[float, float, list[float], list[str]]:
    """
    One evaluation: accuracy on test data, drift vs noisy test, metrics to Datadog.

    Returns accuracy, drift_score, per-feature p-values, and feature names (for plotting).
    """
    model = load_model(MODEL_PATH)
    X_test, y_test = rebuild_test_split()

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))

    log_predictions(pred_logger, y_test, y_pred, X_test)

    X_drift = simulate_drifted_features(X_test)
    p_values, _, drift_score = compute_drift_scores(X_test, X_drift)
    feature_names = list(X_test.columns.astype(str))

    if emit_metrics:
        statsd.gauge("ml.model.accuracy", accuracy)
        statsd.gauge("ml.data_drift.score", drift_score)

    return accuracy, drift_score, p_values, feature_names


def simulate_real_time_monitoring(
    interval_seconds: float = 5.0,
    max_iterations: int | None = None,
) -> None:
    """
    Bonus: periodically re-run monitoring (same test split, new noise each cycle).

    Stops after max_iterations if set; otherwise runs until KeyboardInterrupt.
    """
    pred_logger = setup_prediction_logger()
    iteration = 0
    print(
        f"Real-time mode: every {interval_seconds}s "
        f"(Ctrl+C to stop). max_iterations={max_iterations!r}"
    )
    try:
        while max_iterations is None or iteration < max_iterations:
            accuracy, drift_score, _, _ = run_monitoring_cycle(
                pred_logger, emit_metrics=True
            )
            print(
                f"[iter {iteration + 1}] accuracy={accuracy:.4f} "
                f"drift_score={drift_score:.4f}"
            )
            iteration += 1
            if max_iterations is not None and iteration >= max_iterations:
                break
            time.sleep(interval_seconds)
    except KeyboardInterrupt:
        print("\nStopped by user.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Monitor Iris model and send Datadog metrics.")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Run continuous monitoring every few seconds (bonus).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=5.0,
        help="Seconds between watch iterations (default: 5).",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        help="Optional cap on watch iterations (default: unlimited).",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="Skip matplotlib figure (default: save drift_plot.png and show window).",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Save drift_plot.png but do not open an interactive window.",
    )
    args = parser.parse_args()

    setup_datadog()
    pred_logger = setup_prediction_logger()

    try:
        if args.watch:
            simulate_real_time_monitoring(
                interval_seconds=args.interval,
                max_iterations=args.max_iter,
            )
            return 0

        accuracy, drift_score, p_values, feature_names = run_monitoring_cycle(
            pred_logger, emit_metrics=True
        )
        print(f"Model accuracy (hold-out): {accuracy:.4f}")
        print(f"Average drift score (1 - mean KS p-value): {drift_score:.4f}")
        if not args.no_plot:
            plot_drift_summary(
                feature_names,
                p_values,
                drift_score,
                out_path=DRIFT_PLOT_PATH,
                show_window=not args.no_show,
            )
            if args.no_show:
                print(f"Drift figure saved to: {DRIFT_PLOT_PATH}")
        return 0

    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001 — top-level script boundary
        print(f"Monitoring failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
