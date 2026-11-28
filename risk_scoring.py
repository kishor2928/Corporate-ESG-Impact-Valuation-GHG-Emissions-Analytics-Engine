"""
Multi-Variable Risk & Impact Driver Scoring Pipeline

- High-dimensional cleansing already handled upstream
- Composite ESG Risk Score via weighted z-scores + PCA factor extraction
- Industry-relative and absolute risk tiers
- Variance attribution across cohorts (sector / region / size)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT_PLOTS = Path(__file__).resolve().parents[1] / "outputs" / "plots"
OUT_REPORTS = Path(__file__).resolve().parents[1] / "outputs" / "reports"

# Direction of risk: higher value = higher risk (or invert for beneficial metrics)
RISK_FEATURES = {
    "ghg_intensity_tco2e_per_musd": +1,
    "scope1_plus_2": +1,
    "energy_consumption_mwh": +1,
    "water_consumption_m3": +1,
    "safety_trir": +1,
    "female_workforce_pct": -1,          # higher diversity → lower social risk
    "board_independence_pct": -1,        # higher independence → lower governance risk
}


def load_valued() -> pd.DataFrame:
    path = PROCESSED / "esg_with_impact_valuation.csv"
    if not path.exists():
        # fallback
        path = PROCESSED / "esg_panel_cleaned.csv"
    return pd.read_csv(path)


def compute_composite_scores(df: pd.DataFrame, year: int = 2023) -> pd.DataFrame:
    data = df.query("reporting_year == @year").copy()
    features = list(RISK_FEATURES.keys())

    # Ensure columns exist
    for f in features:
        if f not in data.columns:
            raise KeyError(f"Missing required feature: {f}")

    # Sector-relative z-scores (more meaningful for ESG)
    z_cols = []
    for feat, direction in RISK_FEATURES.items():
        z = data.groupby("sector")[feat].transform(lambda x: (x - x.mean()) / x.std(ddof=0))
        z = z.fillna(0) * direction  # invert beneficial metrics
        col = f"z_{feat}"
        data[col] = z
        z_cols.append(col)

    # Equal-weight composite (can be replaced by optimized weights)
    data["esg_risk_score_raw"] = data[z_cols].mean(axis=1)

    # Percentile rank within full universe (0 = lowest risk, 100 = highest)
    data["esg_risk_percentile"] = data["esg_risk_score_raw"].rank(pct=True) * 100

    # Tier labels
    data["risk_tier"] = pd.cut(
        data["esg_risk_percentile"],
        bins=[-np.inf, 25, 50, 75, np.inf],
        labels=["Low", "Moderate", "Elevated", "High"],
    )

    # PCA for latent risk factors (interpretation aid)
    scaler = StandardScaler()
    X = scaler.fit_transform(data[features].fillna(data[features].median()))
    pca = PCA(n_components=3, random_state=42)
    comps = pca.fit_transform(X)
    data["pca_factor_1"] = comps[:, 0]
    data["pca_factor_2"] = comps[:, 1]
    data["pca_factor_3"] = comps[:, 2]

    loadings = pd.DataFrame(
        pca.components_.T,
        index=features,
        columns=[f"PC{i+1}" for i in range(3)],
    )
    var_explained = pd.Series(pca.explained_variance_ratio_, index=[f"PC{i+1}" for i in range(3)])

    return data, loadings, var_explained


def variance_attribution(df: pd.DataFrame) -> pd.DataFrame:
    """Simple ANOVA-style variance shares by sector / region."""
    overall_var = df["esg_risk_score_raw"].var()
    rows = []
    for grouper in ["sector", "region"]:
        group_means = df.groupby(grouper)["esg_risk_score_raw"].mean()
        between = ((group_means - df["esg_risk_score_raw"].mean()) ** 2 * df.groupby(grouper).size()).sum() / len(df)
        rows.append(
            {
                "dimension": grouper,
                "between_group_var_share": between / overall_var if overall_var > 0 else 0,
                "n_groups": df[grouper].nunique(),
            }
        )
    return pd.DataFrame(rows)


def plot_risk_distribution(df: pd.DataFrame) -> None:
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    sns.histplot(df["esg_risk_percentile"], bins=20, ax=axes[0], color="#3182bd", edgecolor="white")
    axes[0].set_title("ESG Risk Score Distribution (Percentile)")
    axes[0].set_xlabel("Risk Percentile (0 = lowest risk)")
    axes[0].spines[["top", "right"]].set_visible(False)

    tier_counts = df["risk_tier"].value_counts().reindex(["Low", "Moderate", "Elevated", "High"])
    colors = ["#2ca25f", "#99d8c9", "#fc9272", "#de2d26"]
    tier_counts.plot(kind="bar", ax=axes[1], color=colors, rot=0)
    axes[1].set_title("Companies by Risk Tier")
    axes[1].set_ylabel("Count")
    axes[1].spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "risk_score_distribution.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {OUT_PLOTS / 'risk_score_distribution.png'}")


def plot_pca_loadings(loadings: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.heatmap(loadings, annot=True, cmap="RdBu_r", center=0, ax=ax, fmt=".2f")
    ax.set_title("PCA Loadings – Latent Risk Factors")
    plt.tight_layout()
    fig.savefig(OUT_PLOTS / "pca_risk_loadings.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved → {OUT_PLOTS / 'pca_risk_loadings.png'}")


def run_scoring(year: int = 2023) -> pd.DataFrame:
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    df = load_valued()
    scored, loadings, var_exp = compute_composite_scores(df, year=year)

    print(f"\n=== Risk Scoring Summary ({year}) ===")
    print(scored["risk_tier"].value_counts().sort_index().to_string())
    print(f"\nPCA variance explained: {var_exp.round(3).to_dict()}")

    attr = variance_attribution(scored)
    print("\nVariance attribution (between-group share):")
    print(attr.to_string(index=False))

    plot_risk_distribution(scored)
    plot_pca_loadings(loadings)

    # Persist
    cols_out = [
        "company_id",
        "company_name",
        "ticker",
        "sector",
        "region",
        "country",
        "revenue_musd",
        "scope1_plus_2",
        "ghg_intensity_tco2e_per_musd",
        "carbon_damage_usd",
        "esg_risk_score_raw",
        "esg_risk_percentile",
        "risk_tier",
        "pca_factor_1",
        "pca_factor_2",
    ]
    scored[cols_out].to_csv(OUT_REPORTS / f"company_risk_scores_{year}.csv", index=False)
    loadings.to_csv(OUT_REPORTS / "pca_loadings.csv")
    attr.to_csv(OUT_REPORTS / "variance_attribution.csv", index=False)

    with pd.ExcelWriter(OUT_REPORTS / "risk_scoring_report.xlsx", engine="openpyxl") as writer:
        scored[cols_out].sort_values("esg_risk_percentile", ascending=False).to_excel(
            writer, sheet_name="Company_Scores", index=False
        )
        loadings.to_excel(writer, sheet_name="PCA_Loadings")
        attr.to_excel(writer, sheet_name="Variance_Attribution", index=False)
        scored.groupby(["sector", "risk_tier"]).size().unstack(fill_value=0).to_excel(
            writer, sheet_name="Sector_x_Tier"
        )

    print(f"\nScoring artefacts → {OUT_REPORTS}")
    return scored


if __name__ == "__main__":
    run_scoring()
