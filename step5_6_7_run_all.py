"""
Phase 1 — Steps 5 (retry), 6, 7 — Run All
============================================
Using new API key + gpt-5.4 (best available model).

Step 5 retry: Re-extract AFFECTS for 9 failed amino acid nutrients
Step 6: Create ~300 Biomarker↔Biomarker METABOLICALLY_LINKED edges
Step 7: Patient KG wiring (Cypher templates for HAS_RESULT + ATE)
"""

import json
import os
import time
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

# ─── Config ──────────────────────────────────────────────────────────────────

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = "gpt-5.4"

DATA_DIR = Path(__file__).parent / "data"
client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

# Load existing data
with open(DATA_DIR / "nutrients_enriched.json") as f:
    ALL_NUTRIENTS = json.load(f)

with open(DATA_DIR / "biomarkers_enriched.json") as f:
    ALL_BIOMARKERS = json.load(f)

# Biomarker name → LOINC lookup
BIOMARKER_LOOKUP = {}
for b in ALL_BIOMARKERS:
    for key in [b["name"].lower(), b["full_name"].lower(), b.get("short_name", "").lower()]:
        if key:
            BIOMARKER_LOOKUP[key] = b["loinc"]

# Common aliases
ALIASES = {
    "ldl cholesterol": "13457-7", "hdl cholesterol": "2085-9",
    "total cholesterol": "2093-3", "triglycerides": "2571-8",
    "fasting glucose": "1558-6", "glucose": "2345-7",
    "hba1c": "4548-4", "hemoglobin a1c": "4548-4", "a1c": "4548-4",
    "creatinine": "2160-0", "bun": "3094-0", "uric acid": "3084-1",
    "alt": "1742-6", "ast": "1920-8", "alp": "6768-6", "ggt": "2324-2",
    "albumin": "1751-7", "total protein": "2885-2",
    "calcium": "17861-6", "phosphorus": "2777-1", "magnesium": "19123-9",
    "sodium": "2951-2", "potassium": "2823-3",
    "iron": "2498-4", "ferritin": "2276-4", "tibc": "2501-5",
    "transferrin saturation": "14801-1",
    "hemoglobin": "718-7", "hematocrit": "4544-3",
    "wbc": "6690-2", "platelets": "777-3", "rbc": "789-8",
    "tsh": "3016-3", "free t4": "3026-2", "free t3": "3053-6",
    "vitamin d": "1989-3", "25-hydroxyvitamin d": "1989-3",
    "vitamin b12": "2132-9", "folate": "2284-8",
    "crp": "1988-5", "hs-crp": "30522-7", "hscrp": "30522-7",
    "esr": "4537-7", "fibrinogen": "3255-7",
    "homocysteine": "2518-9", "insulin": "2484-4", "fasting insulin": "2484-4",
    "pth": "2731-8", "testosterone": "2986-8", "estradiol": "2243-4",
    "cortisol": "2143-6", "inr": "6301-6", "bilirubin": "1975-2",
    "rdw": "788-0", "mcv": "787-2", "mch": "785-6", "mchc": "786-4",
    "ldh": "2532-0", "procalcitonin": "33959-8",
    "c-reactive protein": "1988-5", "sed rate": "4537-7",
    "serum iron": "2498-4", "total bilirubin": "1975-2",
    "alkaline phosphatase": "6768-6", "blood urea nitrogen": "3094-0",
}
BIOMARKER_LOOKUP.update(ALIASES)


def resolve_biomarker(name: str) -> str | None:
    """Resolve a biomarker name to LOINC code."""
    lower = name.lower().strip()
    loinc = BIOMARKER_LOOKUP.get(lower)
    if loinc:
        return loinc
    # Partial match
    for key, code in BIOMARKER_LOOKUP.items():
        if lower in key or key in lower:
            return code
    return None


def call_gpt(prompt: str, max_tokens: int = 2000) -> dict | None:
    """Call GPT-5.4 with JSON response format.
    GPT-5+ requires 'json' in the message when using response_format."""
    if "json" not in prompt.lower():
        prompt = prompt + "\n\nReturn your response as valid JSON."
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are a medical expert. Always respond in valid JSON format."},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_completion_tokens=max_tokens,
                response_format={"type": "json_object"},
            )
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            if attempt < 2:
                print(f"      Retry ({attempt+1}): {str(e)[:80]}")
                time.sleep(3 * (attempt + 1))
            else:
                print(f"      ✗ Failed: {str(e)[:100]}")
                return None
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5 RETRY: Re-extract AFFECTS for failed nutrients
# ═══════════════════════════════════════════════════════════════════════════════

def step5_retry():
    print("\n" + "=" * 60)
    print("  Step 5 Retry: AFFECTS edges for failed nutrients (gpt-5.4)")
    print("=" * 60)

    # Load existing edges
    existing_path = DATA_DIR / "nutrient_biomarker_affects_raw.json"
    with open(existing_path) as f:
        existing_edges = json.load(f)

    # Find nutrients that already have edges
    nutrients_with_edges = {e["nutrient_usda_id"] for e in existing_edges}

    # Find nutrients missing edges
    failed_nutrients = [n for n in ALL_NUTRIENTS if n["usda_id"] not in nutrients_with_edges]
    print(f"  Nutrients missing edges: {len(failed_nutrients)}")

    if not failed_nutrients:
        print("  All nutrients already have edges. Skipping.")
        return

    for n in failed_nutrients:
        print(f"    - {n['name']}")

    PROMPT = """You are a clinical nutrition researcher. For the nutrient "{name}" ({category}):

List ALL clinical biomarkers that this nutrient is KNOWN to affect when consumed at dietary or supplemental levels. Only include effects supported by published clinical evidence.

For EACH affected biomarker, provide:
1. biomarker_name: standard clinical lab test name
2. direction: "increase" | "decrease" | "complex"
3. strength: "strong" | "moderate" | "weak"
4. mechanism: 1 sentence
5. evidence_level: "A" (meta-analysis) | "B" (RCT) | "C" (observational) | "D" (expert)
6. dose_for_effect: what intake level
7. time_to_effect: how long
8. source: author, journal, year
9. pmid: PubMed ID or "verify"

If no well-established effects, return empty array.
Return: {{"effects": [...]}}"""

    new_edges = []
    for i, nut in enumerate(failed_nutrients):
        prompt = PROMPT.format(name=nut["name"], category=nut["category"])
        data = call_gpt(prompt)
        if data:
            effects = data.get("effects", [])
            for e in effects:
                e["nutrient_name"] = nut["name"]
                e["nutrient_usda_id"] = nut["usda_id"]
            new_edges.extend(effects)
            print(f"    ✓ {nut['name']}: {len(effects)} effects")
        else:
            print(f"    ✗ {nut['name']}: failed")
        time.sleep(0.5)

    # Merge with existing
    all_edges = existing_edges + new_edges
    with open(existing_path, "w") as f:
        json.dump(all_edges, f, indent=2)
    print(f"\n  Total raw edges: {len(all_edges)} (+{len(new_edges)} new)")

    # Resolve and import new edges
    resolved_new = []
    for edge in new_edges:
        loinc = resolve_biomarker(edge.get("biomarker_name", ""))
        if loinc and not loinc.startswith("SYSTOLIC") and not loinc.startswith("DIASTOLIC"):
            edge["loinc_code"] = loinc
            ev = edge.get("evidence_level", "D")
            strength = edge.get("strength", "weak")
            if ev in ("A", "B") and strength in ("strong", "moderate"):
                edge["confidence"] = "green"
            elif ev == "C" and edge.get("pmid", "verify") == "verify":
                edge["confidence"] = "red"
            else:
                edge["confidence"] = "yellow"
            resolved_new.append(edge)

    if resolved_new:
        print(f"  Resolved {len(resolved_new)} new edges. Importing to Neo4j...")
        with driver.session(database=NEO4J_DATABASE) as session:
            session.run("""
                UNWIND $edges AS e
                MATCH (n:Nutrient {usda_id: e.nutrient_usda_id})
                MATCH (b:Biomarker {loinc_code: e.loinc_code})
                MERGE (n)-[r:AFFECTS]->(b)
                SET r.direction = e.direction, r.strength = e.strength,
                    r.mechanism = e.mechanism, r.evidence_level = e.evidence_level,
                    r.dose_for_effect = e.dose_for_effect, r.time_to_effect = e.time_to_effect,
                    r.source = e.source, r.pmid = e.pmid, r.confidence = e.confidence,
                    r.nutrient_name = e.nutrient_name, r.biomarker_name = e.biomarker_name
            """, {"edges": resolved_new})

    # Update resolved file
    resolved_path = DATA_DIR / "nutrient_biomarker_affects_resolved.json"
    with open(resolved_path) as f:
        all_resolved = json.load(f)
    all_resolved.extend(resolved_new)
    with open(resolved_path, "w") as f:
        json.dump(all_resolved, f, indent=2)

    with driver.session(database=NEO4J_DATABASE) as session:
        count = session.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS c").single()["c"]
        print(f"  ✓ Total AFFECTS edges in Neo4j: {count}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: METABOLICALLY_LINKED edges
# ═══════════════════════════════════════════════════════════════════════════════

def step6_metabolic_links():
    print("\n" + "=" * 60)
    print("  Step 6: Biomarker↔Biomarker METABOLICALLY_LINKED edges (gpt-5.4)")
    print("=" * 60)

    cache_path = DATA_DIR / "metabolic_links_raw.json"
    if cache_path.exists():
        print(f"  Loading cached extractions from {cache_path}")
        with open(cache_path) as f:
            all_links = json.load(f)
    else:
        # Pick the ~80 most clinically important biomarkers (skip obscure ones)
        key_biomarkers = [b for b in ALL_BIOMARKERS if b.get("category") in (
            "cbc", "cmp", "lipid", "thyroid", "vitamin", "mineral",
            "inflammation", "hormone", "renal", "hepatic", "metabolic",
            "cardiac", "hematology", "coagulation",
        )]
        print(f"  Processing {len(key_biomarkers)} key biomarkers...")

        PROMPT = """You are a clinical biochemist. For the biomarker "{full_name}" (LOINC: {loinc}, Unit: {unit}):

List all other standard clinical biomarkers that are DIRECTLY metabolically linked to it. Only include those with a known biochemical mechanism — not just statistical correlation.

For each linked biomarker:
1. linked_biomarker_name: standard lab test name
2. pathway: metabolic pathway or system name
3. relationship_type: "same_pathway" | "compensatory" | "precursor_product" | "derived_from" | "feedback_loop" | "organ_function"
4. direction: "positive" (move together) | "negative" (move inversely) | "complex"
5. strength: "strong" | "moderate" | "weak"
6. mechanism: 1 sentence
7. clinical_relevance: why this link matters clinically (1 sentence)

Return: {{"links": [...]}}"""

        all_links = []
        for i, bio in enumerate(key_biomarkers):
            prompt = PROMPT.format(
                full_name=bio["full_name"], loinc=bio["loinc"], unit=bio["unit"]
            )
            data = call_gpt(prompt, max_tokens=1500)
            if data:
                links = data.get("links", [])
                for link in links:
                    link["source_biomarker"] = bio["full_name"]
                    link["source_loinc"] = bio["loinc"]
                all_links.extend(links)
            if (i + 1) % 20 == 0 or i == len(key_biomarkers) - 1:
                print(f"    {i+1}/{len(key_biomarkers)} done ({len(all_links)} links so far)")
            time.sleep(0.5)

        with open(cache_path, "w") as f:
            json.dump(all_links, f, indent=2)
        print(f"  ✓ Cached {len(all_links)} raw links")

    # Resolve and deduplicate
    resolved = []
    seen_pairs = set()
    unresolved_names = set()

    for link in all_links:
        source_loinc = link.get("source_loinc")
        target_name = link.get("linked_biomarker_name", "")
        target_loinc = resolve_biomarker(target_name)

        if not target_loinc or not source_loinc:
            unresolved_names.add(target_name)
            continue
        if target_loinc.startswith("SYSTOLIC") or target_loinc.startswith("DIASTOLIC"):
            continue

        # Deduplicate: A↔B same as B↔A
        pair = tuple(sorted([source_loinc, target_loinc]))
        if pair in seen_pairs or pair[0] == pair[1]:
            continue
        seen_pairs.add(pair)

        link["target_loinc"] = target_loinc
        resolved.append(link)

    print(f"\n  Raw links: {len(all_links)}")
    print(f"  Resolved + deduplicated: {len(resolved)}")
    print(f"  Unresolved biomarker names: {len(unresolved_names)}")

    # Import to Neo4j
    print(f"  Importing {len(resolved)} METABOLICALLY_LINKED edges...")
    batch_size = 100
    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(resolved), batch_size):
            batch = resolved[i:i + batch_size]
            session.run("""
                UNWIND $links AS l
                MATCH (b1:Biomarker {loinc_code: l.source_loinc})
                MATCH (b2:Biomarker {loinc_code: l.target_loinc})
                MERGE (b1)-[r:METABOLICALLY_LINKED]-(b2)
                SET r.pathway = l.pathway,
                    r.relationship_type = l.relationship_type,
                    r.direction = l.direction,
                    r.strength = l.strength,
                    r.mechanism = l.mechanism,
                    r.clinical_relevance = l.clinical_relevance
            """, {"links": batch})
            if (i + batch_size) % 200 == 0 or i + batch_size >= len(resolved):
                print(f"    {min(i + batch_size, len(resolved))}/{len(resolved)} edges")

    with driver.session(database=NEO4J_DATABASE) as session:
        count = session.run("MATCH ()-[r:METABOLICALLY_LINKED]-() RETURN count(r) AS c").single()["c"]
        print(f"  ✓ {count} METABOLICALLY_LINKED edges in Neo4j")

    # Save resolved
    with open(DATA_DIR / "metabolic_links_resolved.json", "w") as f:
        json.dump(resolved, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Patient KG Wiring
# ═══════════════════════════════════════════════════════════════════════════════

def step7_patient_kg():
    print("\n" + "=" * 60)
    print("  Step 7: Patient KG Wiring")
    print("=" * 60)

    with driver.session(database=NEO4J_DATABASE) as session:
        # Create Patient node constraint
        try:
            session.run("CREATE CONSTRAINT patient_id IF NOT EXISTS FOR (p:Patient) REQUIRE p.user_id IS UNIQUE")
            print("  ✓ Patient uniqueness constraint created")
        except Exception as e:
            if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                print("  ~ Patient constraint already exists")
            else:
                print(f"  ✗ {e}")

        # Create indexes for patient edges
        for cypher in [
            "CREATE INDEX patient_result_date IF NOT EXISTS FOR ()-[r:HAS_RESULT]-() ON (r.date)",
            "CREATE INDEX patient_ate_date IF NOT EXISTS FOR ()-[r:ATE]-() ON (r.date)",
        ]:
            try:
                session.run(cypher)
                name = cypher.split("INDEX ")[1].split(" IF")[0]
                print(f"  ✓ Index: {name}")
            except Exception as e:
                if "already exists" in str(e).lower() or "equivalent" in str(e).lower():
                    name = cypher.split("INDEX ")[1].split(" IF")[0]
                    print(f"  ~ {name} already exists")
                else:
                    print(f"  ✗ {e}")

        # Create a test patient with sample data to verify the wiring works
        print("\n  Creating test patient with sample data...")

        TEST_USER_ID = "test-patient-001"

        # Clear any existing test data
        session.run("""
            MATCH (p:Patient {user_id: $uid})
            DETACH DELETE p
        """, {"uid": TEST_USER_ID})

        # Create patient
        session.run("MERGE (p:Patient {user_id: $uid})", {"uid": TEST_USER_ID})

        # Add sample lab results
        sample_labs = [
            {"loinc": "2571-8", "value": 195.0, "unit": "mg/dL", "date": "2026-04-10", "status": "high"},     # Triglycerides
            {"loinc": "2085-9", "value": 38.0, "unit": "mg/dL", "date": "2026-04-10", "status": "low"},       # HDL
            {"loinc": "13457-7", "value": 152.0, "unit": "mg/dL", "date": "2026-04-10", "status": "high"},    # LDL
            {"loinc": "2093-3", "value": 225.0, "unit": "mg/dL", "date": "2026-04-10", "status": "high"},     # Total Cholesterol
            {"loinc": "4548-4", "value": 5.9, "unit": "%", "date": "2026-04-10", "status": "high"},           # HbA1c (prediabetic)
            {"loinc": "718-7", "value": 14.2, "unit": "g/dL", "date": "2026-04-10", "status": "normal"},      # Hemoglobin
            {"loinc": "1742-6", "value": 48.0, "unit": "U/L", "date": "2026-04-10", "status": "normal"},      # ALT
            {"loinc": "1989-3", "value": 22.0, "unit": "ng/mL", "date": "2026-04-10", "status": "normal"},    # Vitamin D
        ]

        for lab in sample_labs:
            session.run("""
                MATCH (p:Patient {user_id: $uid})
                MATCH (b:Biomarker {loinc_code: $loinc})
                CREATE (p)-[:HAS_RESULT {
                    value: $value, unit: $unit, date: date($date),
                    status: $status, source: 'test_data'
                }]->(b)
            """, {"uid": TEST_USER_ID, **lab})

        print(f"    ✓ Added {len(sample_labs)} lab results")

        # Add sample food log
        # First find some food fdc_ids
        sample_foods = []
        for food_search in ["Salmon", "Bread, white", "Butter", "Broccoli", "Egg"]:
            result = session.run("""
                MATCH (f:Food)
                WHERE toLower(f.name) CONTAINS toLower($search)
                RETURN f.fdc_id AS fdc_id, f.name AS name
                LIMIT 1
            """, {"search": food_search})
            record = result.single()
            if record:
                sample_foods.append({
                    "fdc_id": record["fdc_id"],
                    "name": record["name"],
                    "amount_g": 150.0,
                    "meal_type": "dinner",
                    "date": "2026-04-10",
                })

        for food in sample_foods:
            session.run("""
                MATCH (p:Patient {user_id: $uid})
                MATCH (f:Food {fdc_id: $fdc_id})
                CREATE (p)-[:ATE {
                    date: date($date), amount_g: $amount_g,
                    meal_type: $meal_type, source: 'test_data'
                }]->(f)
            """, {"uid": TEST_USER_ID, **food})

        print(f"    ✓ Added {len(sample_foods)} food log entries:")
        for f in sample_foods:
            print(f"      - {f['name']} ({f['amount_g']}g)")

        # ── Test the traversal queries ───────────────────────────────────────

        print("\n  ═══ TESTING TRAVERSAL QUERIES ═══")

        # Query 1: Nutrients that affect patient's flagged biomarkers
        print("\n  Query 1: What nutrients affect the patient's HIGH triglycerides?")
        result = session.run("""
            MATCH (b:Biomarker {loinc_code: '2571-8'})<-[r:AFFECTS]-(n:Nutrient)
            WHERE r.evidence_level IN ['A', 'B']
            RETURN n.name AS nutrient, r.direction AS direction,
                   r.strength AS strength, r.mechanism AS mechanism,
                   r.dose_for_effect AS dose, r.source AS source
            ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
            LIMIT 10
        """)
        for record in result:
            print(f"    {record['nutrient']:30s} → {record['direction']:10s} "
                  f"({record['strength']}) — {record['mechanism'][:60]}...")

        # Query 2: Foods patient ate → nutrients → affecting their biomarkers
        print("\n  Query 2: What foods did the patient eat that relate to their triglycerides?")
        result = session.run("""
            MATCH (p:Patient {user_id: $uid})-[ate:ATE]->(f:Food)-[c:CONTAINS]->(n:Nutrient)-[aff:AFFECTS]->(b:Biomarker {loinc_code: '2571-8'})
            WHERE aff.evidence_level IN ['A', 'B']
            RETURN f.name AS food, n.name AS nutrient,
                   c.amount_per_100g AS per_100g, ate.amount_g AS eaten_g,
                   aff.direction AS direction, aff.strength AS strength
            ORDER BY c.amount_per_100g * ate.amount_g DESC
            LIMIT 10
        """, {"uid": TEST_USER_ID})
        records = list(result)
        if records:
            for record in records:
                intake = record["per_100g"] * record["eaten_g"] / 100
                print(f"    {record['food'][:35]:35s} → {record['nutrient']:20s} "
                      f"({intake:.1f}{' '}) → TG {record['direction']} ({record['strength']})")
        else:
            print("    (no matching food→nutrient→biomarker paths found)")

        # Query 3: Metabolically linked biomarkers
        print("\n  Query 3: Biomarkers linked to patient's HIGH triglycerides?")
        result = session.run("""
            MATCH (b:Biomarker {loinc_code: '2571-8'})-[r:METABOLICALLY_LINKED]-(linked:Biomarker)
            OPTIONAL MATCH (p:Patient {user_id: $uid})-[res:HAS_RESULT]->(linked)
            RETURN linked.name AS biomarker, linked.loinc_code AS loinc,
                   r.pathway AS pathway, r.mechanism AS mechanism,
                   res.value AS patient_value, res.status AS patient_status
            LIMIT 10
        """, {"uid": TEST_USER_ID})
        for record in result:
            val = f" = {record['patient_value']} ({record['patient_status']})" if record['patient_value'] else " (not tested)"
            print(f"    {record['biomarker']:25s}{val}")
            print(f"      Pathway: {record['pathway']}  Mechanism: {record['mechanism'][:60]}...")

        # Count everything
        print("\n  ═══ FINAL KG STATE ═══")
        counts = {}
        for label in ["Biomarker", "Nutrient", "Food", "Patient"]:
            result = session.run(f"MATCH (n:{label}) RETURN count(n) AS c")
            counts[label] = result.single()["c"]
        for rel in ["CONTAINS", "AFFECTS", "METABOLICALLY_LINKED", "HAS_RESULT", "ATE"]:
            result = session.run(f"MATCH ()-[r:{rel}]-() RETURN count(r) AS c")
            counts[rel] = result.single()["c"]

        print(f"  Nodes:")
        for label in ["Biomarker", "Nutrient", "Food", "Patient"]:
            print(f"    {label:25s} {counts[label]:>10,}")
        print(f"  Edges:")
        for rel in ["CONTAINS", "AFFECTS", "METABOLICALLY_LINKED", "HAS_RESULT", "ATE"]:
            print(f"    {rel:25s} {counts[rel]:>10,}")
        total_nodes = sum(counts[l] for l in ["Biomarker", "Nutrient", "Food", "Patient"])
        total_edges = sum(counts[r] for r in ["CONTAINS", "AFFECTS", "METABOLICALLY_LINKED", "HAS_RESULT", "ATE"])
        print(f"  {'TOTAL NODES':25s} {total_nodes:>10,}")
        print(f"  {'TOTAL EDGES':25s} {total_edges:>10,}")

    driver.close()


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Phase 1 — Steps 5 (retry) + 6 + 7")
    print(f"  Model: {MODEL}")
    print("=" * 60)

    step5_retry()
    step6_metabolic_links()
    step7_patient_kg()

    print("\n" + "=" * 60)
    print("  ✓ Steps 5-7 complete.")
    print("  Next: Step 8 (DSPy) — ON HOLD per user request")
    print("=" * 60)


if __name__ == "__main__":
    main()
