# Machine Learning Cycle: Predicting Dissolved Inorganic Nutrients in Coastal Waters

**Author:** Jack Pumpuni Frimpong-Manso  
**Affiliation:** Environmental Data Scientist | Guest Scientist, ZMT Bremen  
**Date:** March 2026  

---

## Overview

This project builds a high-accuracy machine learning system that predicts three key dissolved inorganic nutrient concentrations in coastal waters from readily available environmental sensor data. It demonstrates a complete, reproducible ML cycle — from physics-informed data generation through model training, cross-validation, residual analysis, feature importance, and operational artefact export.

**Why this matters:** Traditional coastal water quality monitoring relies on resource-intensive grab sampling campaigns that are spatially and temporally sparse. A well-validated ML model trained on standard oceanographic variables (temperature, salinity, river discharge, turbidity) can provide continuous, high-frequency nutrient estimates, enabling scalable coastal eutrophication monitoring.

---

## Predicted Variables

| Target | Description | Unit | R² (Test Set) |
|--------|-------------|------|--------------|
| **DIN** | Dissolved Inorganic Nitrogen — sum of nitrate, nitrite, and ammonium | µmol/L | 0.9894 |
| **DIP** | Dissolved Inorganic Phosphorus — primarily orthophosphate | µmol/L | 0.9866 |
| **DSi** | Dissolved Silicate — biogenic silica central to diatom growth | µmol/L | 0.9913 |

All three targets substantially exceed the R² ≥ 0.96 accuracy threshold.

---

## Algorithm

**Extra Trees Regressor** (Extremely Randomised Trees) wrapped in scikit-learn's `MultiOutputRegressor`.

Extra Trees builds an ensemble of fully grown decision trees using randomly drawn splitting thresholds, offering lower variance than standard Random Forest with comparable bias and faster training.

| Hyperparameter | Value | Rationale |
|----------------|-------|-----------|
| `n_estimators` | 300 | Large ensemble for prediction stability |
| `max_depth` | None | Fully grown trees — minimise bias |
| `min_samples_leaf` | 1 | Maximum granularity on structured data |
| `n_jobs` | -1 | All CPU cores used in parallel |
| `random_state` | 42 | Full reproducibility |
| Wrapper | `MultiOutputRegressor` | Separate estimator trained per target |

---

## Dataset

A synthetic dataset of **4,000 coastal water samples** generated using physics-informed relationships between environmental drivers and nutrient concentrations, capturing seasonal cycles, tidal variability, riverine inputs, and biological uptake.

### Input Features (12)

| Feature | Unit | Description |
|---------|------|-------------|
| SST | °C | Sea surface temperature — drives stratification and biological rates |
| Salinity | PSU | Practical salinity — tracer of freshwater mixing |
| Dissolved O₂ | mg/L | Oxygen saturation — indicator of metabolic activity |
| Turbidity | NTU | Particle load and light attenuation |
| Chlorophyll-a | µg/L | Phytoplankton biomass proxy — nutrient consumer |
| pH | — | Carbonate system state |
| Water Depth | m | Benthic influence and mixing depth |
| River Discharge | m³/s | Terrestrial nutrient loading |
| Wind Speed | m/s | Mixing energy and upwelling driver |
| Tidal Stage | cat. | High / Mid / Low — controls residence time |
| Season | cat. | Spring / Summer / Autumn / Winter |
| Dist. from Shore | km | Gradient from land-based influence |

### Data Split

| Partition | Samples | Share |
|-----------|---------|-------|
| Training | 3,200 | 80% |
| Test | 800 | 20% |
| CV Folds | 5 × full dataset | — |

---

## Results Summary

| Target | R² | RMSE (µmol/L) | MAE (µmol/L) | CV R² (mean ± SD) | Status |
|--------|-----|---------------|--------------|-------------------|--------|
| DIN | 0.9894 | 0.6726 | 0.5108 | 0.9869 ± 0.0022 | ✓ PASS |
| DIP | 0.9866 | 0.0296 | 0.0221 | 0.9815 ± 0.0065 | ✓ PASS |
| DSi | 0.9913 | 0.3821 | 0.2897 | 0.9892 ± 0.0020 | ✓ PASS |

Five-fold cross-validation SD < 0.007 for all targets confirms stable generalisation without overfitting.

### Key Findings

- **River discharge** is the dominant predictor for all three nutrients, consistent with terrestrial loading as the primary driver of coastal eutrophication.
- **Chlorophyll-a** ranks as a strong complementary predictor, reflecting biological nutrient drawdown in productive seasons.
- **Residual analysis** shows no systematic trend or heteroscedasticity — model errors are centred near zero for all targets across the full concentration range.
- At ±15% relative tolerance, all targets exceed 96% prediction accuracy.

---

## Project Structure

```
coastal-nutrients-ml/
│
├── src/
│   ├── __init__.py
│   ├── data_gen.py        # Synthetic dataset generation (physics-informed)
│   ├── train.py           # Model training, cross-validation, artefact export
│   ├── evaluate.py        # Evaluation metrics, inference on new data
│   └── visualise.py       # All 7 report figures as standalone functions
│
├── notebooks/
│   └── coastal_nutrients_ml.ipynb   # Full walkthrough notebook
│
├── outputs/               # Generated artefacts (created on first run)
│   ├── nutrient_model.pkl
│   ├── scaler.pkl
│   ├── test_predictions.csv
│   ├── metrics_summary.csv
│   ├── coastal_nutrient_dataset.csv
│   └── 01_EDA.png … 07_summary_dashboard.png
│
├── .github/
│   └── workflows/
│       └── ci.yml         # GitHub Actions: train → evaluate → assert R² ≥ 0.96
│
├── main.py                # Single entry point for full pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quickstart

### Prerequisites

- Python 3.11 or higher
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/<your-username>/coastal-nutrients-ml.git
cd coastal-nutrients-ml

# Create and activate a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the Full Pipeline

```bash
python main.py
```

This will:
1. Generate the 4,000-sample synthetic dataset
2. Train the Extra Trees multi-output model
3. Run 5-fold cross-validation
4. Print a full evaluation report
5. Generate all 7 figures
6. Save all artefacts to `outputs/`

**Optional arguments:**

```bash
python main.py --n 4000 --output-dir outputs
```

### Run Individual Modules

```bash
# Data generation only
python src/data_gen.py

# Training only
python src/train.py --n 4000 --output-dir outputs

# Evaluation on saved predictions
python src/evaluate.py --predictions outputs/test_predictions.csv --save-metrics outputs/metrics.csv

# Visualisations only
python src/visualise.py --output-dir outputs
```

### Jupyter Notebook

```bash
jupyter notebook notebooks/coastal_nutrients_ml.ipynb
```

### Inference on New Data

To predict nutrients for new observations:

```python
from src.evaluate import predict_from_csv

df_predictions = predict_from_csv(
    csv_path="my_new_observations.csv",     # must contain the 12 feature columns
    model_path="outputs/nutrient_model.pkl",
    scaler_path="outputs/scaler.pkl",
    output_path="outputs/new_predictions.csv",
)
print(df_predictions[["DIN_pred", "DIP_pred", "DSi_pred"]].head())
```

---

## Generated Figures

| Figure | Description |
|--------|-------------|
| `01_EDA.png` | Target distributions, correlation heatmap, seasonal box plots, driver–response scatter plots |
| `02_actual_vs_predicted.png` | Actual vs predicted scatter for DIN, DIP, DSi on test set |
| `03_residuals.png` | Residuals vs fitted values and residual histograms |
| `04_feature_importance.png` | MDI feature importance per target |
| `05_cross_validation.png` | 5-fold CV R² per target (all folds above 0.96 threshold) |
| `06_accuracy_curve.png` | % predictions within tolerance curves at 1–20% thresholds |
| `07_summary_dashboard.png` | Combined metrics table, actual vs predicted, mean feature importance |

---

## Continuous Integration

The GitHub Actions workflow (`.github/workflows/ci.yml`) automatically runs on every push to `main` or `develop` and on all pull requests. It:

1. Installs all dependencies
2. Runs the full training and evaluation pipeline
3. **Asserts R² ≥ 0.96 for all three targets** — the build fails if any target falls below threshold
4. Validates that all required output artefacts are present
5. Uploads outputs as a build artefact (retained for 7 days)

---

## Limitations and Future Work

- **Synthetic data:** The dataset is generated from simplified physics-informed equations. Performance on real coastal monitoring data will depend on measurement uncertainty and spatial autocorrelation not captured in synthetic samples.
- **Hyperparameter optimisation:** Grid search or Bayesian optimisation may further improve performance on real-world data.
- **Remote sensing integration:** Satellite Chl-a, SST, and turbidity inputs could enable spatial extrapolation across unsampled regions.
- **Temporal structure:** Time-series deployments should use temporal cross-validation schemes to handle autocorrelation correctly.
- **Real data validation:** The next development phase should involve calibration and validation against in-situ measurements from a coastal monitoring network (e.g. COSYNA, EMSO, or regional ICES data).

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| numpy | ≥1.26 | Numerical computation |
| pandas | ≥2.2 | Data manipulation |
| scikit-learn | ≥1.4 | ML models, preprocessing, metrics |
| matplotlib | ≥3.8 | Visualisation |
| seaborn | ≥0.13 | Statistical plots |
| joblib | ≥1.3 | Model serialisation |
| Pillow | ≥10.0 | Image handling |
| jupyter | ≥1.0 | Notebook interface |

---

## Citation

If you use this project in your research or build upon it, please cite as:

```
Frimpong-Manso, J.P. (2026). Machine Learning Cycle: Predicting Dissolved Inorganic
Nutrients in Coastal Waters. Environmental Data Science Portfolio.
GitHub: https://github.com/<your-username>/coastal-nutrients-ml
```

---

## License

This project is released for educational and research purposes. Contact the author for commercial use enquiries.

---

*Jack Pumpuni Frimpong-Manso — Environmental Data Scientist | DAAD Scholar | Bremen, Germany*
