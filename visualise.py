"""
visualise.py
============
Publication-quality figures for the coastal dissolved inorganic nutrient
prediction pipeline.  Reproduces all 7 figures from the March 2026 report.

Figures produced
----------------
01_EDA.png                  — Target distributions, correlation heatmap,
                              seasonal box plots, driver–response scatter plots
02_actual_vs_predicted.png  — Actual vs predicted scatter (test set)
03_residuals.png            — Residuals vs fitted + residual histograms
04_feature_importance.png   — MDI feature importance per target
05_cross_validation.png     — 5-fold CV R² per target
06_accuracy_curve.png       — % predictions within tolerance curves
07_summary_dashboard.png    — Combined metrics table + scatter + mean importance

Author : Jack Pumpuni Frimpong-Manso
Date   : March 2026
"""

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

warnings.filterwarnings("ignore")

from data_gen import FEATURE_LABELS, FEATURES, TARGETS

# ---------------------------------------------------------------------------
# Colour palette (matches report)
# ---------------------------------------------------------------------------
P = {
    "deep":  "#0a3d62",
    "teal":  "#00b4d8",
    "green": "#2d6a4f",
    "coral": "#e63946",
    "dark":  "#023e8a",
    "mid":   "#1e6091",
    "bg":    "#f0f7ff",
}
TC = {"DIN": P["deep"], "DIP": P["teal"], "DSi": P["green"]}

# Shared rcParams
RC = {
    "figure.facecolor":  "white",
    "axes.facecolor":    P["bg"],
    "axes.grid":         True,
    "grid.color":        "#cce0f0",
    "grid.linewidth":    0.6,
    "font.size":         10,
}


def _apply_rc() -> None:
    plt.rcParams.update(RC)


def _accuracy_within_tolerance(
    y_true: np.ndarray, y_pred: np.ndarray, tol: float
) -> float:
    within = np.abs(y_true - y_pred) / (np.abs(y_true) + 1e-9) <= tol
    return 100.0 * np.mean(within)


# ---------------------------------------------------------------------------
# Figure 1 — EDA
# ---------------------------------------------------------------------------

def plot_eda(df: pd.DataFrame, output_dir: str = "outputs") -> str:
    """Generate EDA panel (Figure 1)."""
    _apply_rc()
    fig = plt.figure(figsize=(20, 20), facecolor="white")
    fig.suptitle(
        "Exploratory Data Analysis — Coastal Water Dissolved Inorganic Nutrients",
        fontsize=15, fontweight="bold", color=P["dark"], y=0.99,
    )
    gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.5, wspace=0.35)

    # Row 0 — target distributions
    for i, (col, color) in enumerate(TC.items()):
        ax = fig.add_subplot(gs[0, i])
        ax.hist(df[col], bins=45, color=color, alpha=0.82, edgecolor="white")
        ax.axvline(
            df[col].mean(), color=P["coral"], lw=2, ls="--",
            label=f"µ={df[col].mean():.2f}",
        )
        ax.set_title(f"{col} Distribution", fontweight="bold", color=P["dark"])
        ax.set_xlabel(f"{col} (µmol/L)")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)

    # Row 1 — correlation heatmap
    ax_h = fig.add_subplot(gs[1, :])
    corr = df[FEATURES + TARGETS].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask,
        cmap=sns.diverging_palette(220, 10, as_cmap=True),
        center=0, vmin=-1, vmax=1, ax=ax_h,
        annot=True, fmt=".2f", annot_kws={"size": 6.5},
        linewidths=0.4, cbar_kws={"shrink": 0.5},
    )
    ax_h.set_title(
        "Feature–Target Correlation Matrix", fontweight="bold",
        color=P["dark"], pad=8,
    )
    ax_h.tick_params(labelsize=7)

    # Row 2 — seasonal box plots
    slabs = ["Spring", "Summer", "Autumn", "Winter"]
    for i, (col, color) in enumerate(TC.items()):
        ax = fig.add_subplot(gs[2, i])
        data_s = [df[df["Season"] == s][col].values for s in range(4)]
        bp = ax.boxplot(
            data_s, patch_artist=True,
            medianprops=dict(color=P["coral"], lw=2),
        )
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_xticklabels(slabs, fontsize=8)
        ax.set_title(f"{col} by Season", fontweight="bold", color=P["dark"])
        ax.set_ylabel(f"{col} (µmol/L)")

    # Row 3 — driver–response scatter plots
    scatter_cfg = [
        ("River_Disc", "DIN", "Salinity", "RdYlBu_r",
         "River Disc (m³/s)", "DIN (µmol/L)", "Salinity (PSU)"),
        ("Chl_a", "DIP", "SST", "coolwarm",
         "Chl-a (µg/L)", "DIP (µmol/L)", "SST (°C)"),
        ("Depth", "DSi", "Turbidity", "YlOrBr",
         "Depth (m)", "DSi (µmol/L)", "Turbidity (NTU)"),
    ]
    for j, (fx, fy, fc, cm, xl, yl, cl) in enumerate(scatter_cfg):
        ax = fig.add_subplot(gs[3, j])
        sc = ax.scatter(df[fx], df[fy], c=df[fc], cmap=cm, alpha=0.4, s=8)
        plt.colorbar(sc, ax=ax, label=cl)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        ax.set_title(f"{fy} vs {fx}", fontweight="bold", color=P["dark"])

    path = os.path.join(output_dir, "01_EDA.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 2 — Actual vs Predicted
# ---------------------------------------------------------------------------

def plot_actual_vs_predicted(
    y_te: np.ndarray, y_pred: np.ndarray,
    metrics: dict, output_dir: str = "outputs",
) -> str:
    """Generate actual vs predicted scatter plots (Figure 2)."""
    _apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="white")
    fig.suptitle(
        "Actual vs Predicted — Test Set (Extra Trees Regressor)",
        fontsize=13, fontweight="bold", color=P["dark"],
    )

    for i, (t, color) in enumerate(TC.items()):
        ax = axes[i]
        ya, yp = y_te[:, i], y_pred[:, i]
        mn, mx = min(ya.min(), yp.min()), max(ya.max(), yp.max())
        ax.scatter(ya, yp, alpha=0.3, s=14, color=color, edgecolors="none")
        ax.plot([mn, mx], [mn, mx], "r--", lw=2, label="1:1 line")
        m = metrics[t]
        ax.set_title(
            f"{t}\nR²={m['R2']:.4f}  ±5% Acc={m['Acc5']:.1f}%  "
            f"±10% Acc={m['Acc10']:.1f}%",
            fontweight="bold", color=P["dark"], fontsize=10,
        )
        ax.set_xlabel(f"Actual {t} (µmol/L)")
        ax.set_ylabel(f"Predicted {t} (µmol/L)")
        ax.legend(fontsize=9)

    plt.tight_layout()
    path = os.path.join(output_dir, "02_actual_vs_predicted.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 3 — Residual Analysis
# ---------------------------------------------------------------------------

def plot_residuals(
    y_te: np.ndarray, y_pred: np.ndarray, output_dir: str = "outputs"
) -> str:
    """Generate residual analysis plots (Figure 3)."""
    _apply_rc()
    fig, axes = plt.subplots(2, 3, figsize=(18, 11), facecolor="white")
    fig.suptitle(
        "Residual Analysis — Test Set",
        fontsize=13, fontweight="bold", color=P["dark"],
    )

    for i, (t, color) in enumerate(TC.items()):
        res = y_te[:, i] - y_pred[:, i]

        axes[0, i].scatter(
            y_pred[:, i], res, alpha=0.3, s=12, color=color, edgecolors="none"
        )
        axes[0, i].axhline(0, color="red", lw=1.5, ls="--")
        axes[0, i].set_title(
            f"{t} Residuals vs Fitted", fontweight="bold", color=P["dark"]
        )
        axes[0, i].set_xlabel(f"Predicted {t}")
        axes[0, i].set_ylabel("Residual")

        axes[1, i].hist(res, bins=50, color=color, alpha=0.82, edgecolor="white")
        axes[1, i].axvline(0, color="red", lw=2, ls="--")
        axes[1, i].set_title(
            f"{t}  µ={res.mean():.3f}  σ={res.std():.3f}",
            fontweight="bold", color=P["dark"],
        )
        axes[1, i].set_xlabel("Residual")
        axes[1, i].set_ylabel("Frequency")

    plt.tight_layout()
    path = os.path.join(output_dir, "03_residuals.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 4 — Feature Importance
# ---------------------------------------------------------------------------

def plot_feature_importance(model, output_dir: str = "outputs") -> str:
    """Generate MDI feature importance bar charts (Figure 4)."""
    _apply_rc()
    imps = {
        t: model.estimators_[i].feature_importances_
        for i, t in enumerate(TARGETS)
    }
    fig, axes = plt.subplots(1, 3, figsize=(19, 7), facecolor="white")
    fig.suptitle(
        "Feature Importance (Mean Decrease in Impurity) — Extra Trees",
        fontsize=13, fontweight="bold", color=P["dark"],
    )

    for i, (t, color) in enumerate(TC.items()):
        ax = axes[i]
        idx = np.argsort(imps[t])
        bar_colors = [
            color if j == idx[-1] else "#b0c4de" for j in idx
        ]
        ax.barh(
            [FEATURE_LABELS[j] for j in idx],
            imps[t][idx],
            color=bar_colors,
            edgecolor="white",
        )
        ax.set_title(
            f"{t} Feature Importance", fontweight="bold", color=P["dark"]
        )
        ax.set_xlabel("MDI Importance")

    plt.tight_layout()
    path = os.path.join(output_dir, "04_feature_importance.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 5 — Cross-Validation Results
# ---------------------------------------------------------------------------

def plot_cross_validation(
    cv_r2: dict[str, list], output_dir: str = "outputs"
) -> str:
    """Generate 5-fold CV R² bar chart (Figure 5)."""
    _apply_rc()
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="white")
    x = np.arange(5)
    w = 0.25

    for j, (t, color) in enumerate(TC.items()):
        ax.bar(
            x + j * w, cv_r2[t], w,
            label=t, color=color, alpha=0.85, edgecolor="white",
        )

    ax.axhline(0.96, color=P["coral"], ls="--", lw=2, label="R²=0.96 threshold")
    ax.set_xticks(x + w)
    ax.set_xticklabels([f"Fold {i + 1}" for i in range(5)])
    ax.set_ylabel("R² Score")
    ax.set_ylim(0.93, 1.005)
    ax.legend()
    ax.set_title(
        "5-Fold Cross-Validation R² per Target",
        fontweight="bold", color=P["dark"],
    )

    plt.tight_layout()
    path = os.path.join(output_dir, "05_cross_validation.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 6 — Accuracy Curve
# ---------------------------------------------------------------------------

def plot_accuracy_curve(
    y_te: np.ndarray, y_pred: np.ndarray, output_dir: str = "outputs"
) -> str:
    """Generate prediction accuracy tolerance curves (Figure 6)."""
    _apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), facecolor="white")
    fig.suptitle(
        "Prediction Accuracy at Various Tolerance Thresholds",
        fontsize=13, fontweight="bold", color=P["dark"],
    )
    tols = np.linspace(0.01, 0.20, 30)

    for i, (t, color) in enumerate(TC.items()):
        ax = axes[i]
        accs = [
            _accuracy_within_tolerance(y_te[:, i], y_pred[:, i], tol)
            for tol in tols
        ]
        ax.plot(tols * 100, accs, color=color, lw=2.5)
        ax.axhline(96, color=P["coral"], ls="--", lw=1.5, label="96% target")
        ax.axvline(5,  color="gray",    ls=":",  lw=1.2, label="±5% tolerance")
        ax.fill_between(tols * 100, accs, alpha=0.15, color=color)
        ax.set_title(f"{t} — Accuracy Curve", fontweight="bold", color=P["dark"])
        ax.set_xlabel("Tolerance (%)")
        ax.set_ylabel("% Predictions Within Tolerance")
        ax.set_ylim(0, 105)
        ax.legend(fontsize=8)

        # Mark 96 % crossing
        for k, a in enumerate(accs):
            if a >= 96:
                ax.scatter([tols[k] * 100], [a], s=80, color=P["coral"], zorder=5)
                ax.annotate(
                    f"{tols[k] * 100:.1f}%",
                    xy=(tols[k] * 100, a),
                    xytext=(tols[k] * 100 + 0.8, a - 4),
                    fontsize=8, color=P["coral"],
                )
                break

    plt.tight_layout()
    path = os.path.join(output_dir, "06_accuracy_curve.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Figure 7 — Summary Dashboard
# ---------------------------------------------------------------------------

def plot_summary_dashboard(
    y_te: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
    cv_r2: dict[str, list],
    model,
    output_dir: str = "outputs",
) -> str:
    """Generate the combined summary dashboard (Figure 7)."""
    _apply_rc()
    imps = {
        t: model.estimators_[i].feature_importances_
        for i, t in enumerate(TARGETS)
    }

    fig = plt.figure(figsize=(21, 16), facecolor="white")
    fig.suptitle(
        "Model Summary Dashboard\n"
        "Dissolved Inorganic Nutrient Prediction — Coastal Waters",
        fontsize=15, fontweight="bold", color=P["dark"], y=0.99,
    )
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.55, wspace=0.38)

    # --- Metrics table ------------------------------------------------------
    ax_tbl = fig.add_subplot(gs[0, :])
    ax_tbl.axis("off")
    rows = [
        [
            t,
            f"{metrics[t]['R2']:.4f}",
            f"{metrics[t]['RMSE']:.4f}",
            f"{metrics[t]['MAE']:.4f}",
            f"{np.mean(cv_r2[t]):.4f}±{np.std(cv_r2[t]):.4f}",
            f"{metrics[t]['Acc5']:.1f}%",
            f"{metrics[t]['Acc10']:.1f}%",
            "✓ PASS" if metrics[t]["R2"] >= 0.96 else "✗ FAIL",
        ]
        for t in TARGETS
    ]
    col_labels = [
        "Target", "R²", "RMSE", "MAE", "CV R²", "±5% Acc", "±10% Acc", "Status"
    ]
    tbl = ax_tbl.table(
        cellText=rows, colLabels=col_labels,
        loc="center", cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(11)
    tbl.scale(1.15, 2.2)
    for j in range(8):
        tbl[0, j].set_facecolor(P["dark"])
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i, row in enumerate(rows):
        fc = "#d4edda" if "✓" in row[-1] else "#f8d7da"
        for j in range(8):
            tbl[i + 1, j].set_facecolor(fc)
    ax_tbl.set_title(
        "Test-Set Performance Summary",
        fontweight="bold", color=P["dark"], pad=18, fontsize=13,
    )

    # --- Actual vs predicted per target ------------------------------------
    for i, (t, color) in enumerate(TC.items()):
        ax = fig.add_subplot(gs[1, i])
        ya, yp = y_te[:, i], y_pred[:, i]
        mn, mx = min(ya.min(), yp.min()), max(ya.max(), yp.max())
        ax.scatter(ya, yp, alpha=0.3, s=8, color=color)
        ax.plot([mn, mx], [mn, mx], "r--", lw=1.5)
        ax.set_title(
            f"{t}  R²={metrics[t]['R2']:.4f}",
            fontweight="bold", color=P["dark"], fontsize=10,
        )
        ax.set_xlabel("Actual (µmol/L)")
        ax.set_ylabel("Predicted (µmol/L)")

    # --- Mean feature importance -------------------------------------------
    ax_fi = fig.add_subplot(gs[2, :])
    mean_imp = np.mean(np.stack(list(imps.values())), axis=0)
    idx_s    = np.argsort(mean_imp)[::-1]
    ax_fi.bar(
        range(12), mean_imp[idx_s],
        color=[P["mid"] if j % 2 == 0 else P["teal"] for j in range(12)],
        edgecolor="white", alpha=0.85,
    )
    ax_fi.set_xticks(range(12))
    ax_fi.set_xticklabels(
        [FEATURE_LABELS[j] for j in idx_s], rotation=30, ha="right"
    )
    ax_fi.set_ylabel("Mean MDI Importance")
    ax_fi.set_title(
        "Mean Feature Importance Across DIN, DIP, DSi",
        fontweight="bold", color=P["dark"],
    )

    path = os.path.join(output_dir, "07_summary_dashboard.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


# ---------------------------------------------------------------------------
# Convenience: generate all figures
# ---------------------------------------------------------------------------

def generate_all_figures(
    df: pd.DataFrame,
    model,
    y_te: np.ndarray,
    y_pred: np.ndarray,
    metrics: dict,
    cv_r2: dict[str, list],
    output_dir: str = "outputs",
) -> list[str]:
    """
    Generate all 7 report figures and return a list of saved paths.

    Parameters
    ----------
    df         : Full dataset DataFrame (used for EDA).
    model      : Fitted MultiOutputRegressor with .estimators_ attribute.
    y_te       : Test-set actuals, shape (n_test, 3).
    y_pred     : Test-set predictions, shape (n_test, 3).
    metrics    : Dict of per-target metric dicts from train.compute_metrics.
    cv_r2      : Dict of per-target CV R² lists from train.train.
    output_dir : Directory to save figures.

    Returns
    -------
    list of str — absolute paths to all 7 saved figures.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths = [
        plot_eda(df, output_dir),
        plot_actual_vs_predicted(y_te, y_pred, metrics, output_dir),
        plot_residuals(y_te, y_pred, output_dir),
        plot_feature_importance(model, output_dir),
        plot_cross_validation(cv_r2, output_dir),
        plot_accuracy_curve(y_te, y_pred, output_dir),
        plot_summary_dashboard(y_te, y_pred, metrics, cv_r2, model, output_dir),
    ]
    print(f"\nAll {len(paths)} figures saved to: {os.path.abspath(output_dir)}/")
    for p in paths:
        print(f"  {os.path.basename(p)}")
    return paths


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    from data_gen import generate_dataset
    from train import train

    parser = argparse.ArgumentParser(
        description="Generate all 7 report figures."
    )
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()

    df     = generate_dataset()
    result = train(df, output_dir=args.output_dir, verbose=False)

    generate_all_figures(
        df=df,
        model=result["model"],
        y_te=result["y_te"],
        y_pred=result["y_pred"],
        metrics=result["metrics"],
        cv_r2=result["cv_r2"],
        output_dir=args.output_dir,
    )
