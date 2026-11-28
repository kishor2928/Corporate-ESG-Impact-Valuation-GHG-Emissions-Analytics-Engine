# Discrepancy Investigation Summary

Total flagged rows: 76 (31.7% of panel)

Breakdown of flag types (overlaps possible):
- Intensity mismatch (>25% vs calculated): 72
- Sector intensity outlier (IQR): 5
- Scope 1 absolute outlier: 10

Recommended actions:
1. Manual review of top intensity mismatches against original BRSR / GRI / CDP filings.
2. Re-extract using the structured LLM prompts (see llm_extraction_prompts.md) with human verification.
3. Document accepted overrides in an audit log before final impact valuation.