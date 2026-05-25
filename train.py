"""
train.py
========
Model training, cross-validation, and artefact persistence for the
coastal dissolved inorganic nutrient prediction pipeline.

Algorithm : Extra Trees Regressor (MultiOutputRegressor wrapper)
Targets   : DIN | DIP | DSi (µmol/L)
Threshold : R² ≥ 0.96 on all targets

Author : Jack Pumpuni Frimpong-Manso
Date   : March 2026
"""

import argparse
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.multioutput import MultiOutputRegressor
from sklearn.preprocessing import StandardScaler

from data_gen import FEATURES, TARGETS, generate_dataset

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
R2_THRESHOLD = 0.96
RANDOM_STATE = 42
TEST_SIZE    = 0.20
N_FOLDS      = 5
N_ESTIMATORS = 300
CV_ESTIMATORS = 200   # lighter ensemble for CV speed


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def accuracy_within_tolerance(
    y_true: np.ndarray, y_pred: np.ndarray, tol: float = 0.05
) -> float:
    """Return % of predictions within ±tol relative error of actuals."""
    within = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-9) <= tol
    return 100.0 * np.mean(within)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute R², RMSE, MAE, and ±5 / ±10 % tolerance accuracy."""
    return {
        "R2":   r2_score(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE":  float(mean_absolute_error(y_true, y_pred)),
        "Acc5":  accuracy_within_tolerance(y_true, y_pred, tol=0.05),
        "Acc10": accuracy_within_tolerance(y_true, y_pred, tol=0.10),
    }


# ---------------------------------------------------------------------------
# Training pipeline
# ---------------------------------------------------------------------------

def build_model() -> MultiOutputRegressor:
    """Instantiate the Extra Trees multi-output regressor."""
    return MultiOutputRegressor(
        ExtraTreesRegressor(
            n_estimators=N_ESTIMATORS,
            max_depth=None,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )


def train(
    df: pd.DataFrame,
    output_dir: str = "outputs",
    verbose: bool = True,
) -> dict:
    """
    Full training pipeline: split → scale → fit → evaluate → cross-validate.

    Parameters
    ----------
    df : pd.DataFrame
        Dataset from data_gen.generate_dataset().
    output_dir : str
        Directory where model artefacts (.pkl) and predictions (.csv) are saved.
    verbose : bool
        Print progress to stdout.

    Returns
    -------
    dict with keys: model, scaler, metrics, cv_r2, X_te, y_te, y_pred
    """
    os.makedirs(output_dir, exist_ok=True)

    X = df[FEATURES].values
    y = df[TARGETS].values

    # --- Train / test split -------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    # --- Feature scaling (fit on train only — no data leakage) --------------
    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)

    # --- Model training -----------------------------------------------------
    if verbose:
        print(f"Training Extra Trees ({N_ESTIMATORS} estimators) on "
              f"{len(X_tr):,} samples …")
    model = build_model()
    model.fit(X_tr_s, y_tr)

    # --- Test-set evaluation ------------------------------------------------
    y_pred = model.predict(X_te_s)
    metrics: dict[str, dict] = {}
    if verbose:
        print(f"\n{'Target':<6}  {'R²':>7}  {'RMSE':>8}  {'MAE':>8}  "
              f"{'±5% Acc':>9}  {'±10% Acc':>10}  Status")
        print("-" * 65)

    all_pass = True
    for i, t in enumerate(TARGETS):
        m = compute_metrics(y_te[:, i], y_pred[:, i])
        metrics[t] = m
        status = "✓ PASS" if m["R2"] >= R2_THRESHOLD else "✗ FAIL"
        if m["R2"] < R2_THRESHOLD:
            all_pass = False
        if verbose:
            print(
                f"{t:<6}  {m['R2']:>7.4f}  {m['RMSE']:>8.4f}  {m['MAE']:>8.4f}  "
                f"{m['Acc5']:>8.1f}%  {m['Acc10']:>9.1f}%  {status}"
            )

    if verbose:
        verdict = "ALL TARGETS PASS ✓" if all_pass else "ONE OR MORE TARGETS FAIL ✗"
        print(f"\n{verdict}  (threshold R² ≥ {R2_THRESHOLD})\n")

    # --- 5-fold cross-validation --------------------------------------------
    if verbose:
        print(f"Running {N_FOLDS}-fold cross-validation …")

    X_all_s = StandardScaler().fit_transform(X)
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    cv_model = MultiOutputRegressor(
        ExtraTreesRegressor(
            n_estimators=CV_ESTIMATORS,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    )

    cv_r2: dict[str, list] = {t: [] for t in TARGETS}
    for fold_idx, (tr_i, te_i) in enumerate(kf.split(X_all_s)):
        cv_model.fit(X_all_s[tr_i], y[tr_i])
        p = cv_model.predict(X_all_s[te_i])
        for i, t in enumerate(TARGETS):
            cv_r2[t].append(r2_score(y[te_i, i], p[:, i]))

    if verbose:
        print(f"\n{'Target':<6}  {'CV R² mean':>12}  {'SD':>8}")
        print("-" * 32)
        for t in TARGETS:
            print(f"{t:<6}  {np.mean(cv_r2[t]):>12.4f}  {np.std(cv_r2[t]):>8.4f}")

    # --- Save artefacts -----------------------------------------------------
    joblib.dump(model,  os.path.join(output_dir, "nutrient_model.pkl"))
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))

    # Save test predictions CSV
    out = pd.DataFrame(X_te, columns=FEATURES)
    for i, t in enumerate(TARGETS):
        out[f"{t}_actual"]    = y_te[:, i]
        out[f"{t}_predicted"] = y_pred[:, i]
    out.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)

    if verbose:
        print(f"\nArtefacts saved to: {os.path.abspath(output_dir)}/")
        print("  nutrient_model.pkl")
        print("  scaler.pkl")
        print("  test_predictions.csv")

    return {
        "model":   model,
        "scaler":  scaler,
        "metrics": metrics,
        "cv_r2":   cv_r2,
        "X_te":    X_te,
        "y_te":    y_te,
        "y_pred":  y_pred,
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train the coastal nutrient prediction model."
    )
    parser.add_argument(
        "--n", type=int, default=4000,
        help="Number of synthetic samples (default: 4000)"
    )
    parser.add_argument(
        "--output-dir", type=str, default="outputs",
        help="Directory for saved artefacts (default: outputs/)"
    )
    args = parser.parse_args()

    df = generate_dataset(n=args.n)
    train(df, output_dir=args.output_dir)
