# Structured LLM Prompts for ESG Disclosure Extraction

These prompts are designed for human-in-the-loop workflows: LLM draft → analyst review → acceptance into the validated dataset.

## scope_emissions_extraction

```
You are an expert ESG data extraction assistant. Extract quantitative GHG emissions
figures from the following sustainability report excerpt.

Rules:
- Return ONLY valid JSON with keys: scope1_tco2e, scope2_tco2e, scope3_tco2e, unit, year, confidence (0-1)
- Prefer location-based Scope 2 if both are present
- Convert units to metric tonnes CO2e if necessary
- If a figure is ambiguous or missing, set the value to null and lower confidence
- Do not invent numbers

Report excerpt:
"""
{text}
"""
```

## target_and_verification

```
Extract net-zero / science-based targets and third-party assurance information.
Return JSON: {has_net_zero: bool, target_year: int|null, verified_by: str|null, assurance_level: str|null}
```

