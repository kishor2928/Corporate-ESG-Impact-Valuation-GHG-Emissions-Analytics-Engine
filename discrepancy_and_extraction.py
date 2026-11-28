"""
Discrepancy Investigation & AI-Assisted Extraction Support

- Statistical outlier checks already performed in data_processing.py
- Cross-disclosure validation rules
- Example structured LLM prompts for parsing qualitative sustainability disclosures
  (human-in-the-loop verification pattern)
"""

from __future__ import annotations

from pathlib import Path
from textwrap import dedent

import pandas as pd

PROCESSED = Path(__file__).resolve().parents[1] / "data" / "processed"
OUT = Path(__file__).resolve().parents[1] / "outputs" / "reports"


def load_anomalies() -> pd.DataFrame:
    # Re-run flagging on cleaned data or load from earlier Excel if present
    df = pd.read_csv(PROCESSED / "esg_panel_cleaned.csv")
    return df[df.get("any_anomaly_flag", False) == True] if "any_anomaly_flag" in df.columns else df.head(0)


EXAMPLE_LLM_PROMPTS = {
    "scope_emissions_extraction": dedent(
        """
        You are an expert ESG data extraction assistant. Extract quantitative GHG emissions
        figures from the following sustainability report excerpt.

        Rules:
        - Return ONLY valid JSON with keys: scope1_tco2e, scope2_tco2e, scope3_tco2e, unit, year, confidence (0-1)
        - Prefer location-based Scope 2 if both are present
        - Convert units to metric tonnes CO2e if necessary
        - If a figure is ambiguous or missing, set the value to null and lower confidence
        - Do not invent numbers

        Report excerpt:
        \"\"\"
        {text}
        \"\"\"
        """
    ).strip(),
    "target_and_verification": dedent(
        """
        Extract net-zero / science-based targets and third-party assurance information.
        Return JSON: {has_net_zero: bool, target_year: int|null, verified_by: str|null, assurance_level: str|null}
        """
    ).strip(),
}


def write_prompt_library() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "llm_extraction_prompts.md"
    with open(path, "w") as f:
        f.write("# Structured LLM Prompts for ESG Disclosure Extraction\n\n")
        f.write(
            "These prompts are designed for human-in-the-loop workflows: "
            "LLM draft → analyst review → acceptance into the validated dataset.\n\n"
        )
        for name, prompt in EXAMPLE_LLM_PROMPTS.items():
            f.write(f"## {name}\n\n```\n{prompt}\n```\n\n")
    print(f"Prompt library written → {path}")


def summarize_discrepancies() -> None:
    """Produce a short discrepancy investigation memo."""
    df = pd.read_csv(PROCESSED / "esg_panel_cleaned.csv")
    if "any_anomaly_flag" not in df.columns:
        print("No anomaly flags present in cleaned file.")
        return

    anom = df[df["any_anomaly_flag"]]
    memo = dedent(
        f"""
        # Discrepancy Investigation Summary

        Total flagged rows: {len(anom)} ({len(anom)/len(df)*100:.1f}% of panel)

        Breakdown of flag types (overlaps possible):
        - Intensity mismatch (>25% vs calculated): {df['flag_intensity_mismatch'].sum() if 'flag_intensity_mismatch' in df else 'n/a'}
        - Sector intensity outlier (IQR): {df['flag_intensity_outlier'].sum() if 'flag_intensity_outlier' in df else 'n/a'}
        - Scope 1 absolute outlier: {df['flag_scope1_outlier'].sum() if 'flag_scope1_outlier' in df else 'n/a'}

        Recommended actions:
        1. Manual review of top intensity mismatches against original BRSR / GRI / CDP filings.
        2. Re-extract using the structured LLM prompts (see llm_extraction_prompts.md) with human verification.
        3. Document accepted overrides in an audit log before final impact valuation.
        """
    ).strip()
    path = OUT / "discrepancy_investigation_memo.md"
    path.write_text(memo)
    print(f"Memo written → {path}")


if __name__ == "__main__":
    write_prompt_library()
    summarize_discrepancies()
