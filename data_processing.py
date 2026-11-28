"""
Data Collection & Validation Module
- Standardization of ESG indicators (Scope 1/2 GHG, energy, water, workforce)
- Statistical outlier detection & cross-disclosure validation
- Missing-value profiling and statistically sound imputation
- Preparation for impact valuation and risk scoring
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "corporate_esg_panel_2021_2023.csv"
PROCESSED_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH)
    df["reporting_year"] = df["reporting_year"].astype(int)
    return df


def profile_missingness(df: pd.DataFrame) -> pd.DataFrame:
    miss = (
        df.isna()
        .mean()
        .mul(100)
        .round(1)
        .sort_values(ascending=False)
        .reset_index()
        .rename(columns={"index": "metric", 0: "pct_missing"})
    )
    return miss


def detect_outliers_iqr(series: pd.Series, k: float = 2.5) -> pd.Series:
    """Return boolean mask of outliers using IQR rule (k=2.5 is moderate)."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - k * iqr, q3 + k * iqr
    return (series < lower) | (series > upper)


def flag_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-disclosure validation + statistical outlier flags."""
    out = df.copy()

    # Intensity vs absolute consistency check
    out["calc_intensity"] = (out["scope1_tco2e"].fillna(0) + out["scope2_tco2e"].fillna(0)) / out[
        "revenue_musd"
    ].clip(lower=1)
    out["intensity_discrepancy_pct"] = (
        (out["ghg_intensity_tco2e_per_musd"] - out["calc_intensity"]).abs()
        / out["calc_intensity"].clip(lower=0.01)
        * 100
    )
    out["flag_intensity_mismatch"] = out["intensity_discrepancy_pct"] > 25

    # Sector-relative intensity outliers
    out["flag_intensity_outlier"] = False
    for sector, grp in out.groupby("sector"):
        mask = detect_outliers_iqr(grp["ghg_intensity_tco2e_per_musd"].dropna())
        out.loc[grp.index[mask], "flag_intensity_outlier"] = True

    # Extreme absolute Scope 1 relative to peers
    out["flag_scope1_outlier"] = False
    for sector, grp in out.groupby("sector"):
        mask = detect_outliers_iqr(grp["scope1_tco2e"].dropna(), k=3.0)
        out.loc[grp.index[mask], "flag_scope1_outlier"] = True

    out["any_anomaly_flag"] = (
        out["flag_intensity_mismatch"] | out["flag_intensity_outlier"] | out["flag_scope1_outlier"]
    )
    return out


def impute_and_normalize(df: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """
    High-dimensional cleansing & imputation for sparse ESG panels.
    Strategy:
    - Numeric ESG metrics → KNN imputation within sector (preserves industry structure)
    - Remaining gaps → sector median
    - Log-transform skewed emission metrics before scaling
    """
    out = df.copy()
    numeric_cols = [
        "scope1_tco2e",
        "scope2_tco2e",
        "scope3_tco2e",
        "ghg_intensity_tco2e_per_musd",
        "energy_consumption_mwh",
        "water_consumption_m3",
        "female_workforce_pct",
        "safety_trir",
        "employees",
        "board_independence_pct",
    ]

    imputation_log = {}

    for sector, idx in out.groupby("sector").groups.items():
        sector_df = out.loc[idx, numeric_cols]
        missing_before = sector_df.isna().sum()

        # KNN only if enough complete rows
        complete_ratio = sector_df.dropna().shape[0] / max(len(sector_df), 1)
        if complete_ratio > 0.25 and sector_df.shape[0] >= 5:
            imputer = KNNImputer(n_neighbors=min(5, sector_df.shape[0] - 1))
            imputed = imputer.fit_transform(sector_df)
            out.loc[idx, numeric_cols] = imputed
        else:
            # Fallback: sector median
            medians = sector_df.median()
            out.loc[idx, numeric_cols] = sector_df.fillna(medians)

        missing_after = out.loc[idx, numeric_cols].isna().sum()
        imputation_log[sector] = {
            "rows": len(idx),
            "missing_before": missing_before.to_dict(),
            "missing_after": missing_after.to_dict(),
        }

    # Final global median safety net
    for col in numeric_cols:
        if out[col].isna().any():
            out[col] = out[col].fillna(out[col].median())

    # Derived totals
    out["scope1_plus_2"] = out["scope1_tco2e"] + out["scope2_tco2e"]
    out["log_scope1"] = np.log1p(out["scope1_tco2e"])
    out["log_intensity"] = np.log1p(out["ghg_intensity_tco2e_per_musd"])

    return out, imputation_log


def standardize_features(df: pd.DataFrame, feature_cols: list[str]) -> Tuple[pd.DataFrame, StandardScaler]:
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[feature_cols])
    scaled_df = pd.DataFrame(scaled, columns=[f"z_{c}" for c in feature_cols], index=df.index)
    return pd.concat([df, scaled_df], axis=1), scaler


def run_pipeline() -> pd.DataFrame:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    raw = load_raw()
    print("=== Missingness Profile (raw) ===")
    print(profile_missingness(raw).head(10).to_string(index=False))

    flagged = flag_anomalies(raw)
    n_anom = flagged["any_anomaly_flag"].sum()
    print(f"\nAnomaly flags raised: {n_anom} rows ({n_anom / len(flagged) * 100:.1f}%)")

    cleaned, log = impute_and_normalize(flagged)
    print("\nImputation complete (sector-aware KNN + median fallback).")

    # Keep only latest year for scoring examples, or full panel
    cleaned.to_csv(PROCESSED_DIR / "esg_panel_cleaned.csv", index=False)
    cleaned.query("reporting_year == 2023").to_csv(PROCESSED_DIR / "esg_2023_cleaned.csv", index=False)

    # Simple Excel export for stakeholders
    with pd.ExcelWriter(PROCESSED_DIR / "esg_cleaned_summary.xlsx", engine="openpyxl") as writer:
        cleaned.head(100).to_excel(writer, sheet_name="Sample_Cleaned", index=False)
        profile_missingness(raw).to_excel(writer, sheet_name="Missingness_Raw", index=False)
        flagged[flagged["any_anomaly_flag"]].to_excel(writer, sheet_name="Anomalies", index=False)

    print(f"\nProcessed data written to {PROCESSED_DIR}")
    return cleaned


if __name__ == "__main__":
    run_pipeline()
