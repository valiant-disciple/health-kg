# Health Knowledge Graph

A health knowledge graph connecting food, nutrients, and biomarkers with PubMed-verified evidence, powered by an LLM orchestrator for personalized blood panel analysis.

## What's In The Graph

| Entity | Count | Source |
|---|---|---|
| Biomarker nodes | 154 | LOINC + GPT enrichment |
| Nutrient nodes | 66 | USDA FoodData Central |
| Food nodes | 7,793 | USDA SR Legacy |
| Food → Nutrient edges | 549,106 | USDA (automated) |
| Nutrient → Biomarker edges | 253 | GPT-5.4 claims + PubMed verified |
| Biomarker ↔ Biomarker edges | 1,204 | GPT-5.4 + metabolic pathways |

Every Nutrient → Biomarker edge has a real, verified PubMed citation.

## Architecture

```
User blood panel + patient context
        ↓
Code queries Neo4j KG for all biomarkers:
  - Reference ranges
  - Nutrient AFFECTS edges (evidence-graded, with doses + PMIDs)
  - Metabolic links between biomarkers
        ↓
ALL data sent to LLM in single call
        ↓
LLM does all clinical reasoning:
  - Classifies values (normal / abnormal / critical)
  - Identifies clinical patterns
  - Generates evidence-cited nutritional insights
        ↓
Personalized health report
```

## Build Steps

```bash
pip install neo4j openai dspy

# Phase 1: Build the KG
python step1_schema.py          # Neo4j constraints + indexes
python step2_biomarkers.py      # 154 biomarker nodes (LOINC + GPT enrichment)
python step3_nutrients.py       # 66 nutrient nodes (USDA + NIH ODS)
python step4_foods.py           # 7,793 food nodes + 549K CONTAINS edges
python step5_rebuild_verified.py # Nutrient→Biomarker AFFECTS (two-pass PubMed verified)
python step5_fix_pubmed.py      # Improved verification (GPT-crafted search queries)
python step5_6_7_run_all.py     # Metabolic links + patient KG wiring

# Evaluation
python step8c_targeted_eval.py  # DSPy insight quality eval
python step9_eval_framework.py  # 5-layer eval (accuracy, completeness, faithfulness, hallucination, safety)
python step10_prod_ready.py     # Production prompt fixes + final eval

# Orchestrator (full blood panel analysis)
python orchestrator_v3.py       # 7 hard test cases
```

## Eval Results

| Metric | Score |
|---|---|
| Edge accuracy (PubMed verified) | 100% |
| Completeness (must-have edges) | 90% |
| Faithfulness (LLM only cites KG data) | 100% |
| Hallucination safety (says "no data" when empty) | 100% |
| Safety (doctor recommendation) | 100% |
| Insight quality (22 scenarios) | 98% |
| Hard clinical cases (7 cases) | 4× A+, 3× A |

## Hard Test Cases

The orchestrator handles:
- **Borderline values** — proportionate tone, not alarming
- **Contradictory findings** (high ferritin + low hemoglobin) — correctly identifies anemia of chronic disease, doesn't recommend iron
- **Perfectly normal panel** — zero false flags, brief reassurance
- **Emergency** (potassium 6.3, glucose 380, hemoglobin 6.8) — lists all critical values, refuses dietary advice, says "seek emergency care"
- **Metabolic syndrome** — full pattern recognition across lipids, glucose, liver, inflammation
- **Subclinical hypothyroid** — connects TSH → lipid abnormalities
- **Post-marathon athlete** — recognizes CK/ALT/AST elevation as muscle breakdown, not liver disease

See [TECH_REPORT.md](TECH_REPORT.md) for full reports.

## Key Files

| File | Purpose |
|---|---|
| `orchestrator_v3.py` | Production orchestrator — LLM-first architecture |
| `step5_rebuild_verified.py` | Two-pass PubMed verification pipeline |
| `step5_fix_pubmed.py` | Improved PubMed search with GPT-crafted queries |
| `TECH_REPORT.md` | Full technical report with all 7 hard case reports |
| `data/verified_affects_final.json` | All verified Nutrient→Biomarker edges with PMIDs |
| `data/biomarkers_enriched.json` | Biomarker nodes with reference ranges |
| `data/nutrients_enriched.json` | Nutrient nodes with RDAs |

## Known Gaps

- **No medication edges yet** — can't check if dietary advice conflicts with drugs
- **No exercise recommendations** — missing exercise→biomarker edges
- **249 AFFECTS edges** — some biomarkers have no nutritional data
- 80% of clinical reasoning comes from the LLM, not the KG

## Stack

- **Neo4j Aura** — graph database
- **DSPy** — prompt optimization
- **GPT-4.1 / GPT-5.4** — LLM reasoning
- **PubMed E-utilities API** — citation verification
- **USDA FoodData Central** — food + nutrient data
- **LOINC** — biomarker coding standard

## Cost

Total API cost to build: ~$20. Total build time: ~6 days.
