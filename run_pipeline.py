"""
End-to-end runner for the Corporate ESG Impact Valuation & Risk Scoring Engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_processing import run_pipeline as run_processing
from impact_valuation import run_valuation
from risk_scoring import run_scoring
from load_to_sql import main as load_sql
from discrepancy_and_extraction import write_prompt_library, summarize_discrepancies


def main() -> None:
    print("=" * 60)
    print("ESG Impact Valuation & GHG Analytics Engine – Full Pipeline")
    print("=" * 60)

    print("\n[1/5] Data collection, validation, anomaly flagging & imputation...")
    run_processing()

    print("\n[2/5] Impact valuation (SCC scenarios) & driver analysis...")
    run_valuation()

    print("\n[3/5] Multi-variable risk scoring & PCA factor extraction...")
    run_scoring()

    print("\n[4/5] Loading analytical tables into SQLite...")
    load_sql()

    print("\n[5/5] Discrepancy memo & LLM prompt library...")
    write_prompt_library()
    summarize_discrepancies()

    print("\n" + "=" * 60)
    print("Pipeline complete. Key artefacts:")
    print("  data/processed/          – cleaned panels & SQLite DB")
    print("  outputs/plots/           – sector damages, drivers, risk distribution")
    print("  outputs/reports/         – Excel + CSV summaries, scores, memos")
    print("=" * 60)


if __name__ == "__main__":
    main()
