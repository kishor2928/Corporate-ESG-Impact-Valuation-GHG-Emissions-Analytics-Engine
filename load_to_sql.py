"""Load cleaned panel + valuations into SQLite for SQL analytics demo."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "data" / "processed" / "esg_analytics.db"


def main() -> None:
    processed = ROOT / "data" / "processed"
    panel = pd.read_csv(processed / "esg_panel_cleaned.csv")
    valued = pd.read_csv(processed / "esg_with_impact_valuation.csv")
    scores_path = ROOT / "outputs" / "reports" / "company_risk_scores_2023.csv"
    scores = pd.read_csv(scores_path) if scores_path.exists() else pd.DataFrame()

    master = (
        panel[["company_id", "company_name", "ticker", "sector", "country", "region"]]
        .drop_duplicates("company_id")
        .assign(industry=lambda d: d["sector"])
    )

    impact = valued.query("reporting_year == 2023")[
        ["company_id", "reporting_year", "scope1_plus_2", "carbon_damage_usd", "carbon_damage_pct_revenue"]
    ]
    if not scores.empty:
        impact = impact.merge(
            scores[["company_id", "esg_risk_percentile", "risk_tier"]],
            on="company_id",
            how="left",
        )

    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(str(DB_PATH))

    master.to_sql("company_master", conn, if_exists="replace", index=False)
    panel[
        [
            "company_id",
            "reporting_year",
            "revenue_musd",
            "scope1_tco2e",
            "scope2_tco2e",
            "scope3_tco2e",
            "ghg_intensity_tco2e_per_musd",
            "energy_consumption_mwh",
            "water_consumption_m3",
            "employees",
            "female_workforce_pct",
            "board_independence_pct",
            "safety_trir",
            "has_net_zero_target",
            "third_party_verified",
        ]
    ].to_sql("esg_disclosures", conn, if_exists="replace", index=False)
    impact.to_sql("impact_valuations", conn, if_exists="replace", index=False)

    conn.execute("CREATE INDEX IF NOT EXISTS idx_esg_year ON esg_disclosures(reporting_year)")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_master_sector ON company_master(sector)")
    conn.commit()

    print(f"SQLite database ready → {DB_PATH}")
    print("Tables:", [r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()])

    print("\nSample query – top sectors by avg damage:")
    q = """
    SELECT m.sector, ROUND(AVG(v.carbon_damage_usd)/1e6, 1) AS avg_damage_musd
    FROM impact_valuations v
    JOIN company_master m ON v.company_id = m.company_id
    GROUP BY m.sector
    ORDER BY avg_damage_musd DESC
    LIMIT 5
    """
    print(pd.read_sql(q, conn).to_string(index=False))
    conn.close()


if __name__ == "__main__":
    main()
