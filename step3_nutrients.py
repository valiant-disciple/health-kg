"""
Phase 1 — Step 3: Import 100 Nutrient Nodes
============================================
Defines the ~100 nutrients tracked by USDA FoodData Central,
enriches each with RDAs from NIH ODS via GPT-4o, loads to Neo4j.

Nutrients include:
  - 13 vitamins
  - 16 minerals
  - Macronutrients (protein, carbs, fat, fiber, water)
  - Fatty acids (saturated, mono, poly, omega-3, omega-6, trans)
  - Amino acids (9 essential)
  - Other (cholesterol, caffeine, alcohol, sugars)
"""

import json
import os
import time
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ─── The ~100 Nutrients ──────────────────────────────────────────────────────
# usda_id from USDA FoodData Central nutrient table

NUTRIENTS = [
    # ── Macronutrients ───────────────────────────────────────────────────────
    {"usda_id": 1003, "name": "Protein", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1005, "name": "Carbohydrates", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1004, "name": "Total Fat", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1079, "name": "Fiber", "unit": "g", "category": "macronutrient"},
    {"usda_id": 2000, "name": "Total Sugars", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1063, "name": "Added Sugars", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1051, "name": "Water", "unit": "g", "category": "macronutrient"},
    {"usda_id": 1008, "name": "Calories", "unit": "kcal", "category": "macronutrient"},
    {"usda_id": 1057, "name": "Starch", "unit": "g", "category": "macronutrient"},

    # ── Vitamins ─────────────────────────────────────────────────────────────
    {"usda_id": 1106, "name": "Vitamin A (RAE)", "unit": "mcg", "category": "vitamin"},
    {"usda_id": 1162, "name": "Vitamin C", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1114, "name": "Vitamin D", "unit": "mcg", "category": "vitamin"},
    {"usda_id": 1109, "name": "Vitamin E (Alpha-Tocopherol)", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1185, "name": "Vitamin K", "unit": "mcg", "category": "vitamin"},
    {"usda_id": 1165, "name": "Thiamin (B1)", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1166, "name": "Riboflavin (B2)", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1167, "name": "Niacin (B3)", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1170, "name": "Pantothenic Acid (B5)", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1175, "name": "Vitamin B6", "unit": "mg", "category": "vitamin"},
    {"usda_id": 1177, "name": "Folate (B9)", "unit": "mcg DFE", "category": "vitamin"},
    {"usda_id": 1178, "name": "Vitamin B12", "unit": "mcg", "category": "vitamin"},
    {"usda_id": 1176, "name": "Biotin (B7)", "unit": "mcg", "category": "vitamin"},
    {"usda_id": 1180, "name": "Choline", "unit": "mg", "category": "vitamin"},

    # ── Minerals ─────────────────────────────────────────────────────────────
    {"usda_id": 1087, "name": "Calcium", "unit": "mg", "category": "mineral"},
    {"usda_id": 1089, "name": "Iron", "unit": "mg", "category": "mineral"},
    {"usda_id": 1090, "name": "Magnesium", "unit": "mg", "category": "mineral"},
    {"usda_id": 1091, "name": "Phosphorus", "unit": "mg", "category": "mineral"},
    {"usda_id": 1092, "name": "Potassium", "unit": "mg", "category": "mineral"},
    {"usda_id": 1093, "name": "Sodium", "unit": "mg", "category": "mineral"},
    {"usda_id": 1095, "name": "Zinc", "unit": "mg", "category": "mineral"},
    {"usda_id": 1098, "name": "Copper", "unit": "mg", "category": "mineral"},
    {"usda_id": 1101, "name": "Manganese", "unit": "mg", "category": "mineral"},
    {"usda_id": 1103, "name": "Selenium", "unit": "mcg", "category": "mineral"},
    {"usda_id": 1099, "name": "Fluoride", "unit": "mcg", "category": "mineral"},
    {"usda_id": 1096, "name": "Chromium", "unit": "mcg", "category": "mineral"},
    {"usda_id": 1102, "name": "Molybdenum", "unit": "mcg", "category": "mineral"},
    {"usda_id": 1100, "name": "Iodine", "unit": "mcg", "category": "mineral"},
    {"usda_id": 1094, "name": "Chloride", "unit": "mg", "category": "mineral"},
    {"usda_id": 1097, "name": "Sulfur", "unit": "mg", "category": "mineral"},

    # ── Fatty Acids ──────────────────────────────────────────────────────────
    {"usda_id": 1258, "name": "Saturated Fat", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1292, "name": "Monounsaturated Fat", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1293, "name": "Polyunsaturated Fat", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1257, "name": "Trans Fat", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1404, "name": "EPA (Eicosapentaenoic Acid, 20:5 n-3)", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1405, "name": "DHA (Docosahexaenoic Acid, 22:6 n-3)", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1270, "name": "ALA (Alpha-Linolenic Acid, 18:3 n-3)", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1269, "name": "Linoleic Acid (18:2 n-6)", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1271, "name": "Arachidonic Acid (20:4 n-6)", "unit": "g", "category": "fatty_acid"},
    {"usda_id": 1272, "name": "Oleic Acid (18:1)", "unit": "g", "category": "fatty_acid"},

    # ── Amino Acids (Essential) ──────────────────────────────────────────────
    {"usda_id": 1221, "name": "Tryptophan", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1222, "name": "Threonine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1223, "name": "Isoleucine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1224, "name": "Leucine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1225, "name": "Lysine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1226, "name": "Methionine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1227, "name": "Phenylalanine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1228, "name": "Valine", "unit": "g", "category": "amino_acid"},
    {"usda_id": 1232, "name": "Histidine", "unit": "g", "category": "amino_acid"},

    # ── Carotenoids / Phytochemicals ─────────────────────────────────────────
    {"usda_id": 1107, "name": "Beta-Carotene", "unit": "mcg", "category": "phytochemical"},
    {"usda_id": 1108, "name": "Alpha-Carotene", "unit": "mcg", "category": "phytochemical"},
    {"usda_id": 1120, "name": "Cryptoxanthin", "unit": "mcg", "category": "phytochemical"},
    {"usda_id": 1122, "name": "Lycopene", "unit": "mcg", "category": "phytochemical"},
    {"usda_id": 1123, "name": "Lutein + Zeaxanthin", "unit": "mcg", "category": "phytochemical"},

    # ── Other ────────────────────────────────────────────────────────────────
    {"usda_id": 1253, "name": "Cholesterol", "unit": "mg", "category": "other"},
    {"usda_id": 1057, "name": "Caffeine", "unit": "mg", "category": "other"},
    {"usda_id": 1018, "name": "Alcohol (Ethanol)", "unit": "g", "category": "other"},
    {"usda_id": 1086, "name": "Theobromine", "unit": "mg", "category": "other"},
]

# Deduplicate
seen = set()
deduped = []
for n in NUTRIENTS:
    key = n["usda_id"]
    if key not in seen:
        seen.add(key)
        deduped.append(n)
NUTRIENTS = deduped
print(f"Defined {len(NUTRIENTS)} unique nutrients")


# ─── LLM Enrichment ─────────────────────────────────────────────────────────

ENRICHMENT_PROMPT = """You are a clinical nutrition expert. For the nutrient below, provide information in JSON format.

Nutrient: {name} (Category: {category}, Unit: {unit})

Return EXACTLY this JSON structure:
{{
  "rda_male_adult": "<number or null if not established>",
  "rda_female_adult": "<number or null>",
  "rda_unit": "<mg, mcg, g, etc.>",
  "upper_limit": "<tolerable upper intake level, number or null>",
  "rda_source": "<e.g., 'NIH ODS 2024' or 'IOM DRI 2006'>",
  "essential": <true if the body cannot synthesise it, false otherwise>,
  "water_soluble": <true/false/null (null for minerals/macros)>,
  "deficiency_symptoms": "<brief, 1-2 sentences>",
  "toxicity_symptoms": "<brief, 1-2 sentences, or 'Not established' if UL not set>",
  "absorption_notes": "<brief, e.g., 'Fat-soluble; take with meals' or 'Competes with zinc for absorption'>",
  "top_food_sources": ["<food1>", "<food2>", "<food3>", "<food4>", "<food5>"],
  "clinical_relevance": "<1 sentence on why this nutrient matters for health>"
}}

Source RDA values from NIH Office of Dietary Supplements. Return ONLY JSON, no markdown."""


def enrich_nutrients(nutrients: list[dict]) -> list[dict]:
    cache_path = DATA_DIR / "nutrients_enriched.json"
    if cache_path.exists():
        print(f"\n  Loading cached enrichment from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    client = OpenAI(api_key=OPENAI_API_KEY)
    enriched = []
    total = len(nutrients)

    print(f"\n  Enriching {total} nutrients via GPT-4o...")

    for i, nut in enumerate(nutrients):
        prompt = ENRICHMENT_PROMPT.format(**nut)

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=400,
                    response_format={"type": "json_object"},
                )
                data = json.loads(response.choices[0].message.content)
                enriched.append({**nut, **data})

                if (i + 1) % 20 == 0 or i == total - 1:
                    print(f"    {i+1}/{total} done")
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2)
                else:
                    print(f"    ✗ Failed for {nut['name']}: {e}")
                    enriched.append(nut)

        time.sleep(0.35)

    with open(cache_path, "w") as f:
        json.dump(enriched, f, indent=2)
    print(f"  ✓ Cached to {cache_path}")

    return enriched


# ─── Neo4j Import ────────────────────────────────────────────────────────────

def import_to_neo4j(nutrients: list[dict]):
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    print(f"\n  Importing {len(nutrients)} nutrients to Neo4j...")

    with driver.session(database=NEO4J_DATABASE) as session:
        for nut in nutrients:
            session.run("""
                MERGE (n:Nutrient {usda_id: $usda_id})
                SET n.name = $name,
                    n.unit = $unit,
                    n.category = $category,
                    n.rda_male_adult = $rda_male_adult,
                    n.rda_female_adult = $rda_female_adult,
                    n.rda_unit = $rda_unit,
                    n.upper_limit = $upper_limit,
                    n.rda_source = $rda_source,
                    n.essential = $essential,
                    n.water_soluble = $water_soluble,
                    n.deficiency_symptoms = $deficiency_symptoms,
                    n.toxicity_symptoms = $toxicity_symptoms,
                    n.absorption_notes = $absorption_notes,
                    n.top_food_sources = $top_food_sources,
                    n.clinical_relevance = $clinical_relevance
            """, {
                "usda_id": nut.get("usda_id"),
                "name": nut.get("name"),
                "unit": nut.get("unit"),
                "category": nut.get("category"),
                "rda_male_adult": str(nut.get("rda_male_adult", "")),
                "rda_female_adult": str(nut.get("rda_female_adult", "")),
                "rda_unit": nut.get("rda_unit", nut.get("unit", "")),
                "upper_limit": str(nut.get("upper_limit", "")),
                "rda_source": nut.get("rda_source", ""),
                "essential": nut.get("essential", False),
                "water_soluble": nut.get("water_soluble"),
                "deficiency_symptoms": nut.get("deficiency_symptoms", ""),
                "toxicity_symptoms": nut.get("toxicity_symptoms", ""),
                "absorption_notes": nut.get("absorption_notes", ""),
                "top_food_sources": nut.get("top_food_sources", []),
                "clinical_relevance": nut.get("clinical_relevance", ""),
            })

    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH (n:Nutrient) RETURN count(n) AS count")
        count = result.single()["count"]
        print(f"  ✓ {count} Nutrient nodes in Neo4j")

    driver.close()


# ─── Spot Check ──────────────────────────────────────────────────────────────

def spot_check(nutrients: list[dict]):
    print(f"\n  ═══ SPOT CHECK: Key nutrient RDAs ═══")
    print(f"  (Verify against NIH ODS DRI tables)")

    key_nutrients = [
        "Vitamin D", "Iron", "Calcium", "Vitamin B12", "Folate (B9)",
        "Vitamin C", "Magnesium", "Zinc", "Potassium", "Sodium",
        "Fiber", "Protein", "EPA (Eicosapentaenoic Acid, 20:5 n-3)",
    ]

    for nut in nutrients:
        if nut.get("name") in key_nutrients:
            print(f"\n  {nut['name']}")
            print(f"    RDA male:   {nut.get('rda_male_adult', 'N/A')} {nut.get('rda_unit', nut.get('unit', ''))}")
            print(f"    RDA female: {nut.get('rda_female_adult', 'N/A')} {nut.get('rda_unit', nut.get('unit', ''))}")
            print(f"    UL:         {nut.get('upper_limit', 'N/A')}")
            print(f"    Essential:  {nut.get('essential', 'N/A')}")
            print(f"    Source:     {nut.get('rda_source', 'N/A')}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Phase 1 — Step 3: Import 100 Nutrient Nodes")
    print("=" * 60)

    enriched = enrich_nutrients(NUTRIENTS)
    spot_check(enriched)
    import_to_neo4j(enriched)

    print(f"\n  ✓ Step 3 complete.")
    print(f"    {len(enriched)} Nutrient nodes created/updated in Neo4j")
    print(f"    Next: Step 4 — Import 5,000 Food nodes + 50K CONTAINS edges from USDA")
    print("=" * 60)


if __name__ == "__main__":
    main()
