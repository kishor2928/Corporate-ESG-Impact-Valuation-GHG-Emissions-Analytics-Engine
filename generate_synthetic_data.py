"""
Generate realistic synthetic corporate ESG / GHG disclosure dataset
for portfolio demonstration of the ESG Impact Valuation & Risk Scoring Engine.

Mirrors real-world patterns:
- High missingness in Scope 3, water, diversity metrics
- Industry-specific intensity ranges
- Geographic variation
- Occasional reporting anomalies / outliers
- Multi-year panel (2021-2023)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

SECTORS = {
    "Energy": {"scope1_base": 8_000_000, "scope2_base": 400_000, "intensity_mu": 450, "water_mu": 12_000},
    "Materials": {"scope1_base": 2_500_000, "scope2_base": 600_000, "intensity_mu": 280, "water_mu": 8_500},
    "Utilities": {"scope1_base": 12_000_000, "scope2_base": 150_000, "intensity_mu": 520, "water_mu": 25_000},
    "Industrials": {"scope1_base": 900_000, "scope2_base": 350_000, "intensity_mu": 95, "water_mu": 3_200},
    "Consumer Discretionary": {"scope1_base": 180_000, "scope2_base": 220_000, "intensity_mu": 35, "water_mu": 1_800},
    "Consumer Staples": {"scope1_base": 250_000, "scope2_base": 280_000, "intensity_mu": 55, "water_mu": 4_500},
    "Health Care": {"scope1_base": 80_000, "scope2_base": 150_000, "intensity_mu": 22, "water_mu": 1_200},
    "Financials": {"scope1_base": 15_000, "scope2_base": 45_000, "intensity_mu": 8, "water_mu": 180},
    "Information Technology": {"scope1_base": 25_000, "scope2_base": 180_000, "intensity_mu": 18, "water_mu": 450},
    "Communication Services": {"scope1_base": 30_000, "scope2_base": 120_000, "intensity_mu": 15, "water_mu": 320},
}

REGIONS = ["North America", "Europe", "Asia-Pacific", "Latin America", "Middle East & Africa"]
COUNTRIES = {
    "North America": ["United States", "Canada", "Mexico"],
    "Europe": ["United Kingdom", "Germany", "France", "Netherlands", "Sweden"],
    "Asia-Pacific": ["Japan", "India", "China", "Australia", "South Korea"],
    "Latin America": ["Brazil", "Chile", "Colombia"],
    "Middle East & Africa": ["United Arab Emirates", "South Africa", "Saudi Arabia"],
}

COMPANY_PREFIXES = [
    "Aether", "Boreal", "Cascade", "Delta", "Ember", "Forge", "Glacier", "Horizon",
    "Ironclad", "Jade", "Kinetic", "Lumen", "Meridian", "Nexus", "Orbit", "Pinnacle",
    "Quantum", "Ridge", "Summit", "Titan", "Unity", "Vanguard", "Willow", "Zenith",
    "Apex", "Beacon", "Crest", "Drift", "Echo", "Flux", "Grove", "Harbor",
]


def _make_company_name(idx: int, sector: str) -> str:
    prefix = COMPANY_PREFIXES[idx % len(COMPANY_PREFIXES)]
    suffixes = {
        "Energy": ["Energy", "Resources", "Petroleum", "Power"],
        "Materials": ["Materials", "Metals", "Chemicals", "Mining"],
        "Utilities": ["Utilities", "Power", "Grid", "Energy"],
        "Industrials": ["Industries", "Engineering", "Systems", "Manufacturing"],
        "Consumer Discretionary": ["Retail", "Group", "Brands", "Consumer"],
        "Consumer Staples": ["Foods", "Consumer", "Goods", "Packaging"],
        "Health Care": ["Health", "Pharma", "Bio", "Medical"],
        "Financials": ["Capital", "Bank", "Financial", "Holdings"],
        "Information Technology": ["Tech", "Systems", "Digital", "Software"],
        "Communication Services": ["Media", "Telecom", "Communications", "Network"],
    }
    return f"{prefix} {RNG.choice(suffixes[sector])}"


def generate_panel(n_companies: int = 80, years: list[int] | None = None) -> pd.DataFrame:
    if years is None:
        years = [2021, 2022, 2023]

    records = []
    company_meta = []

    for i in range(n_companies):
        sector = RNG.choice(list(SECTORS.keys()))
        region = RNG.choice(REGIONS)
        country = RNG.choice(COUNTRIES[region])
        name = _make_company_name(i, sector)
        ticker = f"{name.split()[0][:4].upper()}{RNG.integers(10, 99)}"
        company_id = f"C{i+1:03d}"

        # Base scale factors (log-normal-ish size)
        size_factor = float(np.exp(RNG.normal(0, 0.7)))
        base = SECTORS[sector]
        rev_musd = max(50, base["scope1_base"] * size_factor / 200 + RNG.normal(0, 200))

        company_meta.append(
            {
                "company_id": company_id,
                "company_name": name,
                "ticker": ticker,
                "sector": sector,
                "industry": sector,  # simplified
                "country": country,
                "region": region,
                "revenue_musd_base": rev_musd,
            }
        )

        for year in years:
            # Year-over-year drift
            yoy = 1 + RNG.normal(-0.03 if year > 2021 else 0, 0.08)
            rev = rev_musd * (1 + 0.04 * (year - 2021)) * yoy

            s1 = base["scope1_base"] * size_factor * yoy * RNG.lognormal(0, 0.25)
            s2 = base["scope2_base"] * size_factor * yoy * RNG.lognormal(0, 0.3)
            # Scope 3 often missing or very large
            s3 = s1 * RNG.uniform(2.5, 12) * RNG.lognormal(0, 0.4) if RNG.random() > 0.35 else np.nan

            intensity = (s1 + s2) / max(rev, 1) * RNG.lognormal(0, 0.2)
            energy_mwh = (s1 + s2) * RNG.uniform(1.8, 3.5)  # rough conversion proxy
            water_m3 = base["water_mu"] * size_factor * RNG.lognormal(0, 0.45)
            employees = max(80, int(rev * RNG.uniform(0.8, 4.5)))
            female_pct = np.clip(RNG.normal(0.32, 0.09), 0.08, 0.55)
            board_indep = np.clip(RNG.normal(0.62, 0.12), 0.25, 0.95)
            safety_trir = max(0.05, RNG.lognormal(np.log(1.2), 0.6))

            # Inject controlled anomalies / outliers (~8% of rows)
            if RNG.random() < 0.08:
                if RNG.random() < 0.5:
                    s1 *= RNG.uniform(4.5, 9.0)  # extreme emission spike
                else:
                    intensity *= RNG.uniform(0.05, 0.15)  # unrealistically low intensity

            # Missingness patterns realistic for ESG
            if RNG.random() < 0.12:
                water_m3 = np.nan
            if RNG.random() < 0.18:
                female_pct = np.nan
            if RNG.random() < 0.22:
                safety_trir = np.nan
            if RNG.random() < 0.08:
                s2 = np.nan
            if RNG.random() < 0.05:
                energy_mwh = np.nan

            records.append(
                {
                    "company_id": company_id,
                    "company_name": name,
                    "ticker": ticker,
                    "sector": sector,
                    "country": country,
                    "region": region,
                    "reporting_year": year,
                    "revenue_musd": round(rev, 2),
                    "scope1_tco2e": round(s1, 1) if not np.isnan(s1) else np.nan,
                    "scope2_tco2e": round(s2, 1) if not np.isnan(s2) else np.nan,
                    "scope3_tco2e": round(s3, 1) if not np.isnan(s3) else np.nan,
                    "ghg_intensity_tco2e_per_musd": round(intensity, 3),
                    "energy_consumption_mwh": round(energy_mwh, 1) if not np.isnan(energy_mwh) else np.nan,
                    "water_consumption_m3": round(water_m3, 1) if not np.isnan(water_m3) else np.nan,
                    "employees": employees,
                    "female_workforce_pct": round(female_pct * 100, 1) if not np.isnan(female_pct) else np.nan,
                    "board_independence_pct": round(board_indep * 100, 1),
                    "safety_trir": round(safety_trir, 2) if not np.isnan(safety_trir) else np.nan,
                    "has_net_zero_target": int(RNG.random() > 0.35),
                    "third_party_verified": int(RNG.random() > 0.28),
                }
            )

    df = pd.DataFrame(records)
    meta = pd.DataFrame(company_meta)
    return df, meta


def main() -> None:
    raw_dir = Path(__file__).resolve().parents[1] / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    panel, meta = generate_panel(n_companies=80)
    panel.to_csv(raw_dir / "corporate_esg_panel_2021_2023.csv", index=False)
    meta.to_csv(raw_dir / "company_master.csv", index=False)

    print(f"Generated panel: {panel.shape[0]} rows × {panel.shape[1]} columns")
    print(f"Companies: {panel['company_id'].nunique()}")
    print(f"Missingness overview:")
    print(panel.isna().mean().sort_values(ascending=False).head(8).round(3))
    print(f"\nSaved → {raw_dir}")


if __name__ == "__main__":
    main()
