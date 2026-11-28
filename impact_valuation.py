"""
Impact Valuation & Driver Analysis Module

Quantifies environmental externalities (primarily GHG) in monetary terms
using Social Cost of Carbon (SCC) scenarios and derives key operational /
regional drivers of sustainability performance.

Aligns with:
- GHG Protocol corporate standard
- Value-to-Society (V2S) impact accounting concepts
- SDG 13 (Climate Action), SDG 7 (Affordable & Clean Energy), SDG 12 (Responsible Consumption)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_PLOTS = Path(__file__).resolve().parents[1] / "outputs" / "plots"
OUT_REPORTS = Path(__file__).resolve().parents[1] / "outputs" / "reports"

# Social Cost of Carbon scenarios (USD per tCO2e) – illustrative 2023–2025 ranges
SCC_SCENARIOS = {
    "low_scc_51": 51,      # older US IWG central
    "central_scc_190": 190,  # recent academic / EPA-aligned mid
    "high_scc_300": 300,     # high-damage / precautionary
}


def load_cleaned() -> pd.DataFrame:
    return pd.read_csv(PROCESSED / "esg_panel_cleaned.csv")


def monetize_ghg(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate corporate carbon damages (Value-to-Society) under multiple SCC paths."""
    out = df.copy()
    for name, price in SCC_SCENARIOS.items():
        out[f"carbon_damage_usd_{name}"] = out["scope1_plus_2"] * price
        out[f"carbon_damage_pct_revenue_{name}"] = (
            out[f"carbon_damage_usd_{name}"] / (out["revenue_musd"] * 1_000_000) * 100
        )
    # Primary metric used downstream
    out["carbon_damage_usd"] = out["carbon_damage_usd_central_scc_190"]
    out["carbon_damage_pct_revenue"] = out["carbon_damage_pct_revenue_central_scc_190"]
    return out


def sdg_mapping_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Map core metrics to relevant SDGs (illustrative coverage)."""
    mapping = [
        {"metric": "scope1_plus_2 / intensity", "sdg": "SDG 13 – Climate Action", "relevance": "Core"},
        {"metric": "energy_consumption_mwh", "sdg": "SDG 7 – Affordable & Clean Energy", "relevance": "High"},
        {"metric": "water_consumption_m3", "sdg": "SDG 6 – Clean Water & Sanitation", "relevance": "High"},
        {"metric": "female_workforce_pct", "sdg": "SDG 5 – Gender Equality", "relevance": "Medium"},
        {"metric": "safety_trir", "sdg": "SDG 8 – Decent Work & Economic Growth", "relevance": "Medium"},
        {"metric": "board_independence_pct", "sdg": "SDG 16 – Peace, Justice & Strong Institutions", "relevance": "Governance"},
    ]
    return pd.DataFrame(mapping)


def driver_analysis(df: pd.DataFrame, year: int = 2023) -> Dict:
    """
    Isolate key operational and regional drivers of GHG intensity / carbon damage
    using Random Forest + permutation importance (robust to multicollinearity).
    """
    data = df.query("reporting_year == @year").copy()
    feature_cols = [
        "revenue_musd",
        "employees",
        "energy_consumption_mwh",
        "water_consumption_m3",
        "female_workforce_pct",
        "board_independence_pct",
        "safety_trir",
    ]
    # One-hot sector & region
    dummies = pd.get_dummies(data[["sector", "region"]], drop_first=True)
    X = pd.concat([data[feature_cols], dummies], axis=1).fillna(0)
    y = data["ghg_intensity_tco2e_per_musd"]

    model = RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    model.fit(X, y)

    perm = permutation_importance(model, X, y, n_repeats=15, random_state=42, n_jobs=-1)
    importance = (
        pd.DataFrame({"feature": X.columns, "importance": perm.importances_mean})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return {"model": model, "importance": importance, "r2": model.score(X, y)}


def plot_sector_damages(df: pd.DataFrame, year: int = 2023) -> None:
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    data = df.query("reporting_year == @year")
    sector_agg = (
        data.groupby("sector")
        .agg(
            median_damage_musd=("carbon_damage_usd", lambda x: x.median() / 1e6),
            median_intensity=("ghg_intensity_tco2e_per_musd", "median"),
            n=("company_id", "nunique"),
        )
        .sort_values("median_damage_musd", ascending=True)
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = sns.color_palette("YlOrRd", n_colors=len(sector_agg))
    sector_agg["median_damage_musd"].plot(kind="barh", ax=ax, color=colors)
    ax.set_xlabel("Median Carbon Damage (USD millions, SCC=$190/t)")
    ax.set_title(f"Corporate Carbon Externalities by Sector – {year}")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "sector_carbon_damages.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot → {OUT_PLOTS / 'sector_carbon_damages.png'}")


def plot_driver_importance(importance: pd.DataFrame, top_n: int = 12) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    top = importance.head(top_n).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#2c7fb8")
    ax.set_xlabel("Permutation Importance")
    ax.set_title("Key Drivers of GHG Intensity (Random Forest)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "driver_importance.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot → {OUT_PLOTS / 'driver_importance.png'}")


def run_valuation() -> pd.DataFrame:
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_cleaned()
    valued = monetize_ghg(df)

    # Summary tables
    year = 2023
    latest = valued.query("reporting_year == @year")
    summary = (
        latest.groupby("sector")
        .agg(
            companies=("company_id", "nunique"),
            median_scope1_2_kt=("scope1_plus_2", lambda x: x.median() / 1000),
            median_intensity=("ghg_intensity_tco2e_per_musd", "median"),
            median_damage_musd=("carbon_damage_usd", lambda x: x.median() / 1e6),
            median_damage_pct_rev=("carbon_damage_pct_revenue", "median"),
        )
        .round(2)
        .sort_values("median_damage_musd", ascending=False)
    )
    print("\n=== Impact Valuation Summary (2023, SCC=$190) ===")
    print(summary.to_string())

    drivers = driver_analysis(valued, year=year)
    print(f"\nDriver model R² (in-sample): {drivers['r2']:.3f}")
    print("\nTop drivers of GHG intensity:")
    print(drivers["importance"].head(10).to_string(index=False))

    plot_sector_damages(valued, year)
    plot_driver_importance(drivers["importance"])

    # Persist
    valued.to_csv(PROCESSED / "esg_with_impact_valuation.csv", index=False)
    summary.to_csv(OUT_REPORTS / "sector_impact_summary_2023.csv")
    drivers["importance"].to_csv(OUT_REPORTS / "ghg_intensity_drivers.csv", index=False)
    sdg_mapping_summary(valued).to_csv(OUT_REPORTS / "sdg_metric_mapping.csv", index=False)

    # Excel report
    with pd.ExcelWriter(OUT_REPORTS / "impact_valuation_report.xlsx", engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Sector_Summary")
        drivers["importance"].to_excel(writer, sheet_name="Drivers", index=False)
        latest[
            [
                "company_name",
                "sector",
                "region",
                "scope1_plus_2",
                "ghg_intensity_tco2e_per_musd",
                "carbon_damage_usd",
                "carbon_damage_pct_revenue",
            ]
        ].sort_values("carbon_damage_usd", ascending=False).head(30).to_excel(
            writer, sheet_name="Top_Damage_Companies", index=False
        )

    print(f"\nValuation artefacts written to {OUT_REPORTS}")
    return valued


if __name__ == "__main__":
    run_valuation()
