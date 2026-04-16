"""
Phase 1 — Step 1: Neo4j Schema Setup
=====================================
Creates constraints, indexes, and full-text indexes for the static KG.
Run this ONCE against the Neo4j Aura instance.

Node types created (empty, populated in later steps):
  :Biomarker, :Nutrient, :Food

Edge types used (created implicitly when edges are added):
  CONTAINS (Food → Nutrient)
  AFFECTS (Nutrient → Biomarker)
  METABOLICALLY_LINKED (Biomarker ↔ Biomarker)
"""

import os
import sys
from neo4j import GraphDatabase

# ─── Connection ──────────────────────────────────────────────────────────────

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

# ─── Schema definitions ─────────────────────────────────────────────────────

CONSTRAINTS = [
    # Uniqueness constraints prevent duplicate nodes
    "CREATE CONSTRAINT biomarker_loinc IF NOT EXISTS FOR (b:Biomarker) REQUIRE b.loinc_code IS UNIQUE",
    "CREATE CONSTRAINT nutrient_id IF NOT EXISTS FOR (n:Nutrient) REQUIRE n.usda_id IS UNIQUE",
    "CREATE CONSTRAINT food_id IF NOT EXISTS FOR (f:Food) REQUIRE f.fdc_id IS UNIQUE",
]

INDEXES = [
    # Range indexes for fast property lookups
    "CREATE INDEX biomarker_name IF NOT EXISTS FOR (b:Biomarker) ON (b.name)",
    "CREATE INDEX biomarker_category IF NOT EXISTS FOR (b:Biomarker) ON (b.category)",
    "CREATE INDEX nutrient_name IF NOT EXISTS FOR (n:Nutrient) ON (n.name)",
    "CREATE INDEX nutrient_category IF NOT EXISTS FOR (n:Nutrient) ON (n.category)",
    "CREATE INDEX food_name IF NOT EXISTS FOR (f:Food) ON (f.name)",
    "CREATE INDEX food_group IF NOT EXISTS FOR (f:Food) ON (f.food_group)",
    "CREATE INDEX food_common IF NOT EXISTS FOR (f:Food) ON (f.is_common)",

    # Edge property indexes for traversal filtering
    "CREATE INDEX affects_evidence IF NOT EXISTS FOR ()-[r:AFFECTS]-() ON (r.evidence_level)",
    "CREATE INDEX affects_direction IF NOT EXISTS FOR ()-[r:AFFECTS]-() ON (r.direction)",
    "CREATE INDEX contains_amount IF NOT EXISTS FOR ()-[r:CONTAINS]-() ON (r.amount_per_100g)",
]

# Full-text indexes for user search ("I ate salmon", "what is vitamin D")
FULLTEXT_INDEXES = [
    """CREATE FULLTEXT INDEX food_search IF NOT EXISTS
       FOR (f:Food) ON EACH [f.name, f.short_name]""",
    """CREATE FULLTEXT INDEX biomarker_search IF NOT EXISTS
       FOR (b:Biomarker) ON EACH [b.name, b.short_name]""",
    """CREATE FULLTEXT INDEX nutrient_search IF NOT EXISTS
       FOR (n:Nutrient) ON EACH [n.name]""",
]


def run_schema_setup():
    print("=" * 60)
    print("  Phase 1 — Step 1: Neo4j Schema Setup")
    print("=" * 60)

    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    # Test connection
    try:
        driver.verify_connectivity()
        print(f"\n  ✓ Connected to {NEO4J_URI}")
    except Exception as e:
        print(f"\n  ✗ Connection failed: {e}")
        sys.exit(1)

    # Check existing state
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH (n) RETURN labels(n) AS labels, count(n) AS count")
        existing = {str(r["labels"]): r["count"] for r in result}
        if existing:
            print(f"\n  Existing nodes in database:")
            for labels, count in existing.items():
                print(f"    {labels}: {count}")
            print(f"\n  ⚠ Database is not empty. Schema setup will ADD constraints/indexes")
            print(f"    without deleting existing data (Graphiti nodes are preserved).")

    # Create constraints
    print(f"\n  Creating {len(CONSTRAINTS)} constraints...")
    with driver.session(database=NEO4J_DATABASE) as session:
        for i, cypher in enumerate(CONSTRAINTS):
            try:
                session.run(cypher)
                name = cypher.split("CONSTRAINT ")[1].split(" IF")[0]
                print(f"    ✓ {name}")
            except Exception as e:
                if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                    name = cypher.split("CONSTRAINT ")[1].split(" IF")[0]
                    print(f"    ~ {name} (already exists)")
                else:
                    print(f"    ✗ Failed: {e}")

    # Create range indexes
    print(f"\n  Creating {len(INDEXES)} indexes...")
    with driver.session(database=NEO4J_DATABASE) as session:
        for cypher in INDEXES:
            try:
                session.run(cypher)
                name = cypher.split("INDEX ")[1].split(" IF")[0]
                print(f"    ✓ {name}")
            except Exception as e:
                if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                    name = cypher.split("INDEX ")[1].split(" IF")[0]
                    print(f"    ~ {name} (already exists)")
                else:
                    print(f"    ✗ Failed: {e}")

    # Create full-text indexes
    print(f"\n  Creating {len(FULLTEXT_INDEXES)} full-text indexes...")
    with driver.session(database=NEO4J_DATABASE) as session:
        for cypher in FULLTEXT_INDEXES:
            try:
                session.run(cypher)
                name = cypher.split("INDEX ")[1].split(" IF")[0]
                print(f"    ✓ {name}")
            except Exception as e:
                if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                    name = cypher.split("INDEX ")[1].split(" IF")[0]
                    print(f"    ~ {name} (already exists)")
                else:
                    print(f"    ✗ Failed: {e}")

    # Verify
    print(f"\n  Verifying schema...")
    with driver.session(database=NEO4J_DATABASE) as session:
        # Count constraints
        result = session.run("SHOW CONSTRAINTS")
        constraints = list(result)
        print(f"    Total constraints: {len(constraints)}")

        # Count indexes
        result = session.run("SHOW INDEXES")
        indexes = list(result)
        print(f"    Total indexes: {len(indexes)}")

    driver.close()

    print(f"\n  ✓ Schema setup complete.")
    print(f"    Next: Step 2 — Import 200 Biomarker nodes from LOINC")
    print("=" * 60)


if __name__ == "__main__":
    run_schema_setup()
