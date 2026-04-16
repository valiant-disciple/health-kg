"""
Phase 1 — Step 4: Import Foods + CONTAINS Edges from USDA
==========================================================
Loads ~7,800 SR Legacy foods from USDA FoodData Central CSV files.
Creates Food nodes and CONTAINS edges to existing Nutrient nodes.

Pipeline:
  1. Load USDA CSVs (food.csv, food_nutrient.csv, food_category.csv, food_portion.csv)
  2. Filter and clean food names
  3. Map USDA nutrient_ids to our Nutrient nodes (usda_id)
  4. Batch import to Neo4j
"""

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from neo4j import GraphDatabase

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

USDA_DIR = Path(__file__).parent / "data" / "usda" / "FoodData_Central_sr_legacy_food_csv_2018-04"
DATA_DIR = Path(__file__).parent / "data"

# Our Nutrient usda_ids (from step3)
with open(DATA_DIR / "nutrients_enriched.json") as f:
    OUR_NUTRIENTS = {n["usda_id"] for n in json.load(f)}


def load_categories() -> dict:
    """Load food categories: id → description."""
    cats = {}
    with open(USDA_DIR / "food_category.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cats[row["id"]] = row["description"]
    print(f"  Loaded {len(cats)} food categories")
    return cats


def load_portions() -> dict:
    """Load food portions: fdc_id → {gram_weight, description}."""
    portions = {}
    with open(USDA_DIR / "food_portion.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fdc_id = row["fdc_id"]
            if fdc_id not in portions:  # keep first portion (usually the standard one)
                gw = row.get("gram_weight", "")
                if gw:
                    try:
                        portions[fdc_id] = {
                            "gram_weight": float(gw),
                            "description": row.get("portion_description", "") or row.get("modifier", ""),
                        }
                    except ValueError:
                        pass
    print(f"  Loaded portions for {len(portions)} foods")
    return portions


def load_foods(categories: dict, portions: dict) -> list[dict]:
    """Load and clean food records."""
    foods = []
    with open(USDA_DIR / "food.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fdc_id = int(row["fdc_id"])
            name = row["description"]
            cat_id = row.get("food_category_id", "")
            category = categories.get(cat_id, "Unknown")

            portion = portions.get(str(fdc_id), {})

            foods.append({
                "fdc_id": fdc_id,
                "name": name,
                "food_group": category,
                "serving_g": portion.get("gram_weight"),
                "serving_desc": portion.get("description", ""),
            })

    print(f"  Loaded {len(foods)} foods from USDA SR Legacy")
    return foods


def load_nutrient_amounts() -> dict:
    """Load nutrient amounts: fdc_id → [{nutrient_id, amount}, ...]."""
    amounts = defaultdict(list)
    matched = 0
    skipped = 0

    with open(USDA_DIR / "food_nutrient.csv") as f:
        reader = csv.DictReader(f)
        for row in reader:
            nutrient_id = int(row["nutrient_id"])
            if nutrient_id not in OUR_NUTRIENTS:
                skipped += 1
                continue

            amount_str = row.get("amount", "")
            if not amount_str:
                continue
            try:
                amount = float(amount_str)
            except ValueError:
                continue

            if amount <= 0:
                continue

            amounts[int(row["fdc_id"])].append({
                "nutrient_usda_id": nutrient_id,
                "amount_per_100g": amount,
            })
            matched += 1

    print(f"  Loaded {matched:,} nutrient amounts ({skipped:,} skipped — nutrients not in our set)")
    print(f"  Foods with nutrient data: {len(amounts):,}")
    return dict(amounts)


def import_to_neo4j(foods: list[dict], nutrient_amounts: dict):
    """Import foods and CONTAINS edges to Neo4j in batches."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # ── Import Food nodes in batches ─────────────────────────────────────────
    print(f"\n  Importing {len(foods)} Food nodes...")
    batch_size = 500

    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(foods), batch_size):
            batch = foods[i:i + batch_size]
            session.run("""
                UNWIND $foods AS f
                MERGE (food:Food {fdc_id: f.fdc_id})
                SET food.name = f.name,
                    food.food_group = f.food_group,
                    food.serving_g = f.serving_g,
                    food.serving_desc = f.serving_desc
            """, {"foods": batch})

            if (i + batch_size) % 2000 == 0 or i + batch_size >= len(foods):
                print(f"    {min(i + batch_size, len(foods))}/{len(foods)} food nodes")

    # Verify food count
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH (f:Food) RETURN count(f) AS count")
        count = result.single()["count"]
        print(f"  ✓ {count:,} Food nodes in Neo4j")

    # ── Import CONTAINS edges in batches ─────────────────────────────────────
    # Build flat list of edges
    edges = []
    for fdc_id, nutrients in nutrient_amounts.items():
        for n in nutrients:
            edges.append({
                "fdc_id": fdc_id,
                "nutrient_usda_id": n["nutrient_usda_id"],
                "amount_per_100g": n["amount_per_100g"],
            })

    print(f"\n  Importing {len(edges):,} CONTAINS edges...")
    edge_batch_size = 2000

    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(edges), edge_batch_size):
            batch = edges[i:i + edge_batch_size]
            session.run("""
                UNWIND $edges AS e
                MATCH (f:Food {fdc_id: e.fdc_id})
                MATCH (n:Nutrient {usda_id: e.nutrient_usda_id})
                MERGE (f)-[r:CONTAINS]->(n)
                SET r.amount_per_100g = e.amount_per_100g,
                    r.data_source = 'USDA FDC SR Legacy'
            """, {"edges": batch})

            if (i + edge_batch_size) % 10000 == 0 or i + edge_batch_size >= len(edges):
                print(f"    {min(i + edge_batch_size, len(edges)):,}/{len(edges):,} edges")

    # Verify edge count
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH ()-[r:CONTAINS]->() RETURN count(r) AS count")
        count = result.single()["count"]
        print(f"  ✓ {count:,} CONTAINS edges in Neo4j")

    driver.close()


def main():
    print("=" * 60)
    print("  Phase 1 — Step 4: Import Foods + CONTAINS Edges")
    print("=" * 60)

    # Load USDA data
    categories = load_categories()
    portions = load_portions()
    foods = load_foods(categories, portions)
    nutrient_amounts = load_nutrient_amounts()

    # Import to Neo4j
    import_to_neo4j(foods, nutrient_amounts)

    # Summary
    print(f"\n  ═══ SUMMARY ═══")
    with open(DATA_DIR / "nutrients_enriched.json") as f:
        nutrients = json.load(f)

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))
    with driver.session(database=NEO4J_DATABASE) as session:
        bio_count = session.run("MATCH (b:Biomarker) RETURN count(b) AS c").single()["c"]
        nut_count = session.run("MATCH (n:Nutrient) RETURN count(n) AS c").single()["c"]
        food_count = session.run("MATCH (f:Food) RETURN count(f) AS c").single()["c"]
        contains_count = session.run("MATCH ()-[r:CONTAINS]->() RETURN count(r) AS c").single()["c"]
    driver.close()

    print(f"  Biomarker nodes:    {bio_count:,}")
    print(f"  Nutrient nodes:     {nut_count:,}")
    print(f"  Food nodes:         {food_count:,}")
    print(f"  CONTAINS edges:     {contains_count:,}")
    print(f"  Total nodes:        {bio_count + nut_count + food_count:,}")

    print(f"\n  ✓ Step 4 complete.")
    print(f"    Next: Step 5 — Create 500 Nutrient→Biomarker AFFECTS edges")
    print("=" * 60)


if __name__ == "__main__":
    main()
