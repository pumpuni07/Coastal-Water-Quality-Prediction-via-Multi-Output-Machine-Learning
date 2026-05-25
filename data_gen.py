"""
data_gen.py
===========
Synthetic coastal water dataset generator.

Generates 4,000 physics-informed samples with seasonal cycles, tidal
variability, riverine inputs, and biological uptake processes for three
dissolved inorganic nutrient targets: DIN, DIP, DSi.

Author : Jack Pumpuni Frimpong-Manso
Date   : March 2026
"""

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Feature and target column names
# ---------------------------------------------------------------------------
FEATURES = [
    "SST", "Salinity", "DO", "Turbidity", "Chl_a",
    "pH", "Depth", "River_Disc", "Wind", "Tidal", "Season", "Dist",
]
FEATURE_LABELS = [
    "SST", "Salinity", "DO", "Turbidity", "Chl-a",
    "pH", "Depth", "River Disc", "Wind Spd", "Tidal", "Season", "Dist Shore",
]
TARGETS = ["DIN", "DIP", "DSi"]

UNITS = {
    "SST": "°C",
    "Salinity": "PSU",
    "DO": "mg/L",
    "Turbidity": "NTU",
    "Chl_a": "µg/L",
    "pH": "—",
    "Depth": "m",
    "River_Disc": "m³/s",
    "Wind": "m/s",
    "Tidal": "cat.",
    "Season": "cat.",
    "Dist": "km",
    "DIN": "µmol/L",
    "DIP": "µmol/L",
    "DSi": "µmol/L",
}


def generate_dataset(n: int = 4000, noise_frac: float = 0.03,
                     random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic coastal water quality dataset.

    Parameters
    ----------
    n : int
        Number of samples to generate (default 4,000).
    noise_frac : float
        Fractional noise level applied to each nutrient signal (default 0.03,
        i.e. 3 % of signal standard deviation).
    random_state : int
        NumPy random seed for reproducibility (default 42).

    Returns
    -------
    pd.DataFrame
        DataFrame with 12 environmental feature columns and 3 nutrient target
        columns (DIN, DIP, DSi).
    """
    rng = np.random.default_rng(random_state)

    # --- Categorical drivers ------------------------------------------------
    season = rng.integers(0, 4, n)          # 0=Spring, 1=Summer, 2=Autumn, 3=Winter
    tidal  = rng.integers(0, 3, n)          # 0=Low, 1=Mid, 2=High

    # --- Continuous environmental features ----------------------------------
    sst      = 15 + 8 * np.sin(season * np.pi / 2) + rng.normal(0, 1.2, n)
    salinity = 33 - 0.5 * tidal + rng.normal(0, 0.7, n)
    depth    = np.clip(rng.exponential(12, n) + 1, 1, 60)
    dist     = rng.exponential(5, n)
    rdis     = np.abs(rng.lognormal(2, 1, n))
    wind     = np.abs(rng.normal(6, 2.5, n))
    chl      = np.abs(rng.lognormal(0.8, 0.7, n))
    turb     = np.abs(rng.lognormal(1.2, 0.8, n))
    ph       = np.clip(rng.normal(8.1, 0.18, n), 7.4, 8.6)
    do_      = np.clip(8.5 - 0.15 * sst + rng.normal(0, 0.4, n), 4, 12)

    # --- Physics-informed nutrient signals ----------------------------------
    DIN_base = (
        12 + 0.45 * rdis - 0.32 * salinity + 0.22 * turb - 0.55 * chl
        + 1.6 * (season == 0) - 0.9 * (season == 1)
        + 0.06 * wind ** 1.3 - 0.1 * depth
    )
    DIP_base = (
        0.6 + 0.016 * rdis - 0.012 * salinity + 0.012 * turb - 0.022 * chl
        + 0.09 * (season == 0) - 0.045 * (season == 1)
        + 0.003 * wind ** 1.2 - 0.004 * depth
    )
    DSi_base = (
        8 + 0.28 * rdis - 0.17 * salinity + 0.12 * turb - 0.22 * chl
        + 0.9 * (season == 0) - 0.6 * (season == 1)
        + 0.04 * wind ** 1.1 - 0.06 * depth
    )

    DIN = np.clip(
        DIN_base + rng.normal(0, noise_frac * np.std(DIN_base), n), 0.5, 60
    )
    DIP = np.clip(
        DIP_base + rng.normal(0, noise_frac * np.std(DIP_base), n), 0.01, 3.5
    )
    DSi = np.clip(
        DSi_base + rng.normal(0, noise_frac * np.std(DSi_base), n), 0.5, 40
    )

    # --- Assemble DataFrame -------------------------------------------------
    df = pd.DataFrame({
        "SST":        sst,
        "Salinity":   salinity,
        "DO":         do_,
        "Turbidity":  turb,
        "Chl_a":      chl,
        "pH":         ph,
        "Depth":      depth,
        "River_Disc": rdis,
        "Wind":       wind,
        "Tidal":      tidal,
        "Season":     season,
        "Dist":       dist,
        "DIN":        DIN,
        "DIP":        DIP,
        "DSi":        DSi,
    })

    return df


if __name__ == "__main__":
    df = generate_dataset()
    print(f"Dataset shape : {df.shape}")
    print(f"DIN  range    : [{df['DIN'].min():.2f}, {df['DIN'].max():.2f}] µmol/L")
    print(f"DIP  range    : [{df['DIP'].min():.3f}, {df['DIP'].max():.3f}] µmol/L")
    print(f"DSi  range    : [{df['DSi'].min():.2f}, {df['DSi'].max():.2f}] µmol/L")
    print(df.describe().round(3))
