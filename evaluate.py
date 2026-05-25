"""
evaluate.py
===========
Load saved model artefacts and evaluate on new or held-out data.

Produces a formatted console report and optionally saves a metrics CSV.
Can also be used to run inference on any CSV with matching feature columns.

Author : Jack Pumpuni Frimpong-Manso
Date   : March 2026
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from data_gen import FEATURES, TARGETS

R2_THRESHOLD = 0.96


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def accuracy_within_tolerance(
    y_true: np.ndarray, y_pred: np.ndarray, tol: float
) -> float:
    """Return % of predictions within ±tol relative error of actuals."""
    within = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-9) <= tol
    return 100.0 * np.mean(within)


def evaluate_predictions(
    y_true: np.ndarray, y_pred: np.ndarray
) -> dict[str, dict]:
    """
    Compute per-target metrics for all three nutrients.

    Parameters
    ----------
    y_true : np.ndarray, shape (n, 3)
    y_pred : np.ndarray, shape (n, 3)

    Returns
    -------
    dict mapping target name → metric dict.
    """
    results = {}
    for i, t in enumerate(TARGETS):
        yt, yp = y_true[:, i], y_pred[:, i]
        results[t] = {
            "R2":    r2_score(yt, yp),
            "RMSE":  float(np.sqrt(mean_squared_error(yt, yp))),
            "MAE":   float(mean_absolute_error(yt, yp)),
            "Acc5":  accuracy_within_tolerance(yt, yp, 0.05),
            "Acc10": accuracy_within_tolerance(yt, yp, 0.10),
            "Acc15": accuracy_within_tolerance(yt, yp, 0.15),
        }
    return results


def print_report(results: dict[str, dict]) -> None:
    """Pretty-print the evaluation report to stdout."""
    sep = "=" * 72
    print(f"\n{sep}")
    print("  EVALUATION REPORT — Coastal Dissolved Inorganic Nutrient Model")
    print(sep)
    header = (
        f"{'Target':<6}  {'R²':>7}  {'RMSE':>8}  {'MAE':>8}  "
        f"{'±5% Acc':>9}  {'±10% Acc':>10}  {'±15% Acc':>10}  Status"
    )
    print(header)
    print("-" * 72)
    all_pass = True
    for t, m in results.items():
        status = "✓ PASS" if m["R2"] >= R2_THRESHOLD else "✗ FAIL"
        if m["R2"] < R2_THRESHOLD:
            all_pass = False
        print(
            f"{t:<6}  {m['R2']:>7.4f}  {m['RMSE']:>8.4f}  {m['MAE']:>8.4f}  "
            f"{m['Acc5']:>8.1f}%  {m['Acc10']:>9.1f}%  {m['Acc15']:>9.1f}%  {status}"
        )
    print("-" * 72)
    verdict = "ALL TARGETS PASS" if all_pass else "ONE OR MORE TARGETS FAIL"
    print(f"  Result: {verdict}  (threshold R² ≥ {R2_THRESHOLD})")
    print(f"{sep}\n")


def save_metrics_csv(results: dict[str, dict], path: str) -> None:
    """Save metrics dict to CSV."""
    rows = [{"Target": t, **m} for t, m in results.items()]
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"Metrics saved → {path}")


# ---------------------------------------------------------------------------
# Inference helper
# ---------------------------------------------------------------------------

def predict_from_csv(
    csv_path: str,
    model_path: str = "outputs/nutrient_model.pkl",
    scaler_path: str = "outputs/scaler.pkl",
    output_path: str | None = None,
) -> pd.DataFrame:
    """
    Run inference on a CSV file containing the 12 feature columns.

    Parameters
    ----------
    csv_path : str
        Path to input CSV with columns matching FEATURES.
    model_path : str
        Path to saved nutrient_model.pkl.
    scaler_path : str
        Path to saved scaler.pkl.
    output_path : str | None
        If provided, save predictions CSV to this path.

    Returns
    -------
    pd.DataFrame with original features and DIN_pred, DIP_pred, DSi_pred columns.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required feature columns: {missing}")

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    X_s    = scaler.transform(df[FEATURES].values)
    y_pred = model.predict(X_s)

    for i, t in enumerate(TARGETS):
        df[f"{t}_pred"] = y_pred[:, i]

    if output_path:
        df.to_csv(output_path, index=False)
        print(f"Predictions saved → {output_path}")

    return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate the coastal nutrient model on test predictions CSV."
    )
    parser.add_argument(
        "--predictions", type=str, default="outputs/test_predictions.csv",
        help="Path to test_predictions.csv (default: outputs/test_predictions.csv)"
    )
    parser.add_argument(
        "--save-metrics", type=str, default=None,
        help="Optional path to save a metrics CSV (e.g. outputs/metrics.csv)"
    )
    args = parser.parse_args()

    if not os.path.exists(args.predictions):
        raise FileNotFoundError(
            f"Predictions file not found: {args.predictions}\n"
            "Run train.py first to generate it."
        )

    df = pd.read_csv(args.predictions)
    y_true = df[[f"{t}_actual"    for t in TARGETS]].values
    y_pred = df[[f"{t}_predicted" for t in TARGETS]].values

    results = evaluate_predictions(y_true, y_pred)
    print_report(results)

    if args.save_metrics:
        os.makedirs(os.path.dirname(args.save_metrics) or ".", exist_ok=True)
        save_metrics_csv(results, args.save_metrics)
