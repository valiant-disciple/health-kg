"""
Phase 1 — Step 5: Create Nutrient → Biomarker AFFECTS Edges
=============================================================
The high-value edges. No database has these structured.
GPT-4.1 drafts them, we verify.

For each of our 66 nutrients, ask: "which clinical biomarkers does this
nutrient affect when consumed at dietary or supplemental levels?"

Expected: ~5 edges per nutrient = ~330 edges (quality over quantity).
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

# Load our existing nodes for cross-referencing
with open(DATA_DIR / "nutrients_enriched.json") as f:
    NUTRIENTS = json.load(f)

with open(DATA_DIR / "biomarkers_enriched.json") as f:
    BIOMARKERS = json.load(f)

# Build lookup: biomarker name variations → loinc_code
BIOMARKER_LOOKUP = {}
for b in BIOMARKERS:
    # Add all name variations for matching
    for key in [b["name"].lower(), b["full_name"].lower(), b.get("short_name", "").lower()]:
        if key:
            BIOMARKER_LOOKUP[key] = b["loinc"]
    # Common aliases
    aliases = {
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
        "homocysteine": "2518-9",
        "insulin": "2484-4", "fasting insulin": "2484-4",
        "pth": "2731-8", "parathyroid hormone": "2731-8",
        "testosterone": "2986-8", "estradiol": "2243-4",
        "cortisol": "2143-6",
        "pt": "5902-2", "inr": "6301-6",
        "ldh": "2532-0", "bilirubin": "1975-2",
        "rdw": "788-0", "mcv": "787-2",
        "prothrombin time": "5902-2",
        "blood pressure": "SYSTOLIC_BP",  # not a LOINC but we handle it
        "systolic blood pressure": "SYSTOLIC_BP",
        "diastolic blood pressure": "DIASTOLIC_BP",
    }
    BIOMARKER_LOOKUP.update(aliases)

print(f"Loaded {len(NUTRIENTS)} nutrients, {len(BIOMARKERS)} biomarkers")
print(f"Biomarker lookup has {len(BIOMARKER_LOOKUP)} name variations")

# ─── The Prompt ──────────────────────────────────────────────────────────────

EXTRACTION_PROMPT = """You are a clinical nutrition researcher with deep expertise in how dietary nutrients affect clinical laboratory biomarkers.

For the nutrient "{name}" ({category}):

List ALL clinical biomarkers (standard blood/urine lab tests) that this nutrient is KNOWN to affect when consumed at dietary or supplemental levels. Only include effects supported by published clinical evidence (RCTs, meta-analyses, or large cohort studies).

For EACH affected biomarker, provide:
1. biomarker_name: standard clinical lab test name (e.g., "LDL Cholesterol", "Hemoglobin", "TSH")
2. direction: "increase" | "decrease" | "complex" (if bidirectional or dose-dependent)
3. strength: "strong" (consistent across multiple meta-analyses) | "moderate" (shown in RCTs) | "weak" (observational or small studies only)
4. mechanism: 1 sentence explaining the biochemical mechanism
5. evidence_level: "A" (meta-analysis/systematic review) | "B" (RCT) | "C" (observational study) | "D" (expert opinion or mechanistic only)
6. dose_for_effect: what intake level is needed (e.g., "2-4g EPA+DHA/day")
7. time_to_effect: how long before the biomarker changes (e.g., "4-12 weeks")
8. source: specific paper — author(s), journal, year. Be as specific as possible.
9. pmid: PubMed ID if you are confident it's correct. Write "verify" if unsure. Do NOT fabricate.

Rules:
- Only include WELL-ESTABLISHED effects with real clinical evidence.
- Do NOT include speculative, preliminary, or in-vitro-only findings.
- Do NOT include effects that only occur at toxic/pharmacological doses (must be achievable through diet or standard supplementation).
- If the nutrient has no well-established effects on any biomarker, return an empty array.
- For nutrients like water, starch, or calories that don't directly affect specific biomarkers, return an empty array.

Return as a JSON object: {{"effects": [...]}}"""


def extract_affects_edges() -> list[dict]:
    """Use GPT-4.1 to draft all Nutrient → Biomarker AFFECTS edges."""
    cache_path = DATA_DIR / "nutrient_biomarker_affects_raw.json"
    if cache_path.exists():
        print(f"\n  Loading cached extractions from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    client = OpenAI(api_key=OPENAI_API_KEY)
    all_edges = []
    total = len(NUTRIENTS)

    print(f"\n  Extracting AFFECTS edges for {total} nutrients via GPT-4.1...")
    print(f"  (This will take ~5-8 minutes and ~$1-2 in API costs)")

    for i, nut in enumerate(NUTRIENTS):
        prompt = EXTRACTION_PROMPT.format(name=nut["name"], category=nut["category"])

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="gpt-4.1",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=2000,
                    response_format={"type": "json_object"},
                )
                data = json.loads(response.choices[0].message.content)
                effects = data.get("effects", [])

                for effect in effects:
                    effect["nutrient_name"] = nut["name"]
                    effect["nutrient_usda_id"] = nut["usda_id"]

                all_edges.extend(effects)

                if (i + 1) % 10 == 0 or i == total - 1:
                    print(f"    {i+1}/{total} nutrients done ({len(all_edges)} edges so far)")
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(3)
                else:
                    print(f"    ✗ Failed for {nut['name']}: {e}")

        time.sleep(0.5)  # rate limit

    # Cache
    with open(cache_path, "w") as f:
        json.dump(all_edges, f, indent=2)
    print(f"  ✓ Cached {len(all_edges)} raw edges to {cache_path}")

    return all_edges


def resolve_and_validate(raw_edges: list[dict]) -> list[dict]:
    """Resolve biomarker names to LOINC codes and validate."""
    resolved = []
    unresolved = []
    duplicates = set()

    for edge in raw_edges:
        bio_name = edge.get("biomarker_name", "").lower().strip()

        # Try to resolve to LOINC code
        loinc = BIOMARKER_LOOKUP.get(bio_name)

        # Try partial matching if exact match fails
        if not loinc:
            for key, code in BIOMARKER_LOOKUP.items():
                if bio_name in key or key in bio_name:
                    loinc = code
                    break

        if not loinc or loinc.startswith("SYSTOLIC") or loinc.startswith("DIASTOLIC"):
            unresolved.append(edge)
            continue

        # Deduplicate: same nutrient → same biomarker
        dedup_key = f"{edge['nutrient_usda_id']}_{loinc}"
        if dedup_key in duplicates:
            continue
        duplicates.add(dedup_key)

        edge["loinc_code"] = loinc
        edge["resolved"] = True
        resolved.append(edge)

    print(f"\n  Resolution results:")
    print(f"    Resolved:   {len(resolved)} edges (matched to LOINC codes)")
    print(f"    Unresolved: {len(unresolved)} edges (biomarker not in our graph)")
    print(f"    Duplicates removed: {len(raw_edges) - len(resolved) - len(unresolved)}")

    if unresolved:
        # Show unique unresolved biomarker names
        unresolved_names = set(e.get("biomarker_name", "?") for e in unresolved)
        print(f"\n  Unresolved biomarker names ({len(unresolved_names)} unique):")
        for name in sorted(unresolved_names)[:20]:
            print(f"    - {name}")
        if len(unresolved_names) > 20:
            print(f"    ... and {len(unresolved_names) - 20} more")

    return resolved


def classify_confidence(edges: list[dict]) -> dict:
    """Classify edges by confidence level."""
    green = []   # high confidence — evidence A/B, strong/moderate strength
    yellow = []  # medium — evidence C or weak strength, needs verification
    red = []     # low — pmid says "verify" AND evidence C/D

    for edge in edges:
        ev = edge.get("evidence_level", "D")
        strength = edge.get("strength", "weak")
        pmid = edge.get("pmid", "verify")

        if ev in ("A", "B") and strength in ("strong", "moderate"):
            edge["confidence"] = "green"
            green.append(edge)
        elif ev == "C" and pmid == "verify":
            edge["confidence"] = "red"
            red.append(edge)
        else:
            edge["confidence"] = "yellow"
            yellow.append(edge)

    print(f"\n  Confidence classification:")
    print(f"    🟢 GREEN  (high confidence, accept):  {len(green)}")
    print(f"    🟡 YELLOW (verify citation):           {len(yellow)}")
    print(f"    🔴 RED    (low confidence, review):    {len(red)}")

    return {"green": green, "yellow": yellow, "red": red, "all": edges}


def import_to_neo4j(edges: list[dict]):
    """Import validated AFFECTS edges to Neo4j."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    print(f"\n  Importing {len(edges)} AFFECTS edges to Neo4j...")

    with driver.session(database=NEO4J_DATABASE) as session:
        batch_size = 100
        for i in range(0, len(edges), batch_size):
            batch = edges[i:i + batch_size]
            session.run("""
                UNWIND $edges AS e
                MATCH (n:Nutrient {usda_id: e.nutrient_usda_id})
                MATCH (b:Biomarker {loinc_code: e.loinc_code})
                MERGE (n)-[r:AFFECTS]->(b)
                SET r.direction = e.direction,
                    r.strength = e.strength,
                    r.mechanism = e.mechanism,
                    r.evidence_level = e.evidence_level,
                    r.dose_for_effect = e.dose_for_effect,
                    r.time_to_effect = e.time_to_effect,
                    r.source = e.source,
                    r.pmid = e.pmid,
                    r.confidence = e.confidence,
                    r.nutrient_name = e.nutrient_name,
                    r.biomarker_name = e.biomarker_name
            """, {"edges": batch})

            if (i + batch_size) % 200 == 0 or i + batch_size >= len(edges):
                print(f"    {min(i + batch_size, len(edges))}/{len(edges)} edges")

    # Verify
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS count")
        count = result.single()["count"]
        print(f"  ✓ {count} AFFECTS edges in Neo4j")

        # Show distribution by evidence level
        result = session.run("""
            MATCH ()-[r:AFFECTS]->()
            RETURN r.evidence_level AS level, count(r) AS count
            ORDER BY count DESC
        """)
        print(f"\n  Evidence level distribution:")
        for record in result:
            print(f"    {record['level']}: {record['count']} edges")

        # Show distribution by confidence
        result = session.run("""
            MATCH ()-[r:AFFECTS]->()
            RETURN r.confidence AS conf, count(r) AS count
            ORDER BY count DESC
        """)
        print(f"\n  Confidence distribution:")
        for record in result:
            print(f"    {record['conf']}: {record['count']} edges")

    driver.close()


def show_examples(edges: list[dict], n: int = 15):
    """Show sample edges for review."""
    print(f"\n  ═══ SAMPLE EDGES FOR REVIEW ═══")

    # Show some high-confidence ones
    green = [e for e in edges if e.get("confidence") == "green"][:n]
    for e in green:
        print(f"\n  [{e['confidence'].upper()}] {e['nutrient_name']} → {e['biomarker_name']}")
        print(f"    Direction: {e['direction']}  Strength: {e['strength']}  Evidence: {e['evidence_level']}")
        print(f"    Mechanism: {e['mechanism']}")
        print(f"    Dose: {e['dose_for_effect']}  Time: {e['time_to_effect']}")
        print(f"    Source: {e['source']}")
        print(f"    PMID: {e['pmid']}")


def main():
    print("=" * 60)
    print("  Phase 1 — Step 5: Nutrient → Biomarker AFFECTS Edges")
    print("=" * 60)

    # 1. Extract via LLM
    raw_edges = extract_affects_edges()
    print(f"\n  Total raw edges extracted: {len(raw_edges)}")

    # 2. Resolve biomarker names to LOINC codes
    resolved = resolve_and_validate(raw_edges)

    # 3. Classify confidence
    classified = classify_confidence(resolved)

    # 4. Import ALL resolved edges (green + yellow + red) — we tag them with confidence
    import_to_neo4j(resolved)

    # 5. Show examples for manual review
    show_examples(resolved)

    # 6. Save full results for verification
    output_path = DATA_DIR / "nutrient_biomarker_affects_resolved.json"
    with open(output_path, "w") as f:
        json.dump(resolved, f, indent=2)
    print(f"\n  ✓ Saved {len(resolved)} resolved edges to {output_path}")
    print(f"    Review this file to verify citations and accuracy.")

    # Summary
    print(f"\n  ═══ STEP 5 SUMMARY ═══")
    print(f"    Raw edges extracted:    {len(raw_edges)}")
    print(f"    Resolved to LOINC:      {len(resolved)}")
    print(f"    Green (high conf):      {len(classified['green'])}")
    print(f"    Yellow (verify):        {len(classified['yellow'])}")
    print(f"    Red (low conf):         {len(classified['red'])}")
    print(f"\n  Next: Step 6 — Biomarker↔Biomarker METABOLICALLY_LINKED edges")
    print("=" * 60)


if __name__ == "__main__":
    main()
