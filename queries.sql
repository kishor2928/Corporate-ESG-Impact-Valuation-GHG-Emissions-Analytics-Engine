-- Example analytical queries for the ESG Impact Valuation Engine
-- Run against the populated SQLite database

-- 1. Sector-level GHG intensity and carbon damage ranking (latest year)
SELECT
    m.sector,
    COUNT(DISTINCT d.company_id) AS n_companies,
    ROUND(AVG(d.ghg_intensity_tco2e_per_musd), 2) AS avg_intensity,
    ROUND(AVG(v.carbon_damage_usd) / 1e6, 2) AS avg_damage_musd,
    ROUND(AVG(v.esg_risk_percentile), 1) AS avg_risk_pctile
FROM esg_disclosures d
JOIN company_master m ON d.company_id = m.company_id
JOIN impact_valuations v ON d.company_id = v.company_id AND d.reporting_year = v.reporting_year
WHERE d.reporting_year = 2023
GROUP BY m.sector
ORDER BY avg_damage_musd DESC;

-- 2. Companies with high damage relative to revenue (potential transition risk)
SELECT
    m.company_name,
    m.sector,
    m.region,
    ROUND(v.carbon_damage_pct_revenue, 2) AS damage_pct_rev,
    ROUND(d.ghg_intensity_tco2e_per_musd, 2) AS intensity,
    v.risk_tier
FROM impact_valuations v
JOIN company_master m ON v.company_id = m.company_id
JOIN esg_disclosures d ON v.company_id = d.company_id AND v.reporting_year = d.reporting_year
WHERE v.reporting_year = 2023
  AND v.carbon_damage_pct_revenue > 5
ORDER BY v.carbon_damage_pct_revenue DESC
LIMIT 15;

-- 3. Year-over-year intensity change (improvement / deterioration)
WITH yoy AS (
    SELECT
        company_id,
        reporting_year,
        ghg_intensity_tco2e_per_musd,
        LAG(ghg_intensity_tco2e_per_musd) OVER (PARTITION BY company_id ORDER BY reporting_year) AS prev_intensity
    FROM esg_disclosures
)
SELECT
    m.company_name,
    m.sector,
    y.reporting_year,
    ROUND(y.ghg_intensity_tco2e_per_musd, 2) AS intensity,
    ROUND(y.prev_intensity, 2) AS prev_intensity,
    ROUND((y.ghg_intensity_tco2e_per_musd - y.prev_intensity) / NULLIF(y.prev_intensity, 0) * 100, 1) AS pct_change
FROM yoy y
JOIN company_master m ON y.company_id = m.company_id
WHERE y.prev_intensity IS NOT NULL
  AND y.reporting_year = 2023
ORDER BY pct_change
LIMIT 10;

-- 4. Regional risk concentration
SELECT
    m.region,
    COUNT(*) AS n,
    ROUND(AVG(v.esg_risk_percentile), 1) AS avg_risk,
    SUM(CASE WHEN v.risk_tier IN ('Elevated', 'High') THEN 1 ELSE 0 END) AS elevated_or_high
FROM impact_valuations v
JOIN company_master m ON v.company_id = m.company_id
WHERE v.reporting_year = 2023
GROUP BY m.region
ORDER BY avg_risk DESC;
