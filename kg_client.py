"""
Health KG Client — The ONLY way to query the knowledge graph.
==============================================================
Every script, every service, every orchestrator imports from here.
No direct Neo4j queries anywhere else.

Handles:
  - Biomarker lookup (fulltext + exact match + aliases)
  - LOINC aliasing (hs-CRP → CRP, etc.)
  - AFFECTS edge retrieval (with evidence filtering)
  - METABOLICALLY_LINKED retrieval
  - Food/nutrient lookups
  - Patient data read/write
  - Connection pooling + retry logic
"""

import os
import time
from dataclasses import dataclass, field
from neo4j import GraphDatabase

# ─── Connection (singleton) ─────────────────────────────────────────────────

_driver = None

def get_driver():
    global _driver
    if _driver is None:
        _driver = GraphDatabase.driver(
            os.getenv("NEO4J_URI", ""),
            auth=(os.getenv("NEO4J_USER", ""), os.getenv("NEO4J_PASSWORD", "")),
            max_connection_lifetime=300,
            connection_acquisition_timeout=30,
        )
    return _driver

def get_session():
    return get_driver().session(database=os.getenv("NEO4J_DATABASE", ""))

def close():
    global _driver
    if _driver:
        _driver.close()
        _driver = None


# ─── LOINC Aliases ──────────────────────────────────────────────────────────
# Some biomarkers have AFFECTS edges under a different LOINC code

LOINC_ALIASES = {
    "30522-7": "1988-5",   # hs-CRP → CRP
    "1558-6": "2345-7",    # Fasting Glucose (plasma) → Glucose (serum)
}


# ─── Retry wrapper ──────────────────────────────────────────────────────────

def _retry(fn, retries=3, delay=2):
    """Run a Neo4j query function with retry on connection failure."""
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
            else:
                raise e


# ─── Data classes ────────────────────────────────────────────────────────────

@dataclass
class BiomarkerInfo:
    loinc: str
    name: str
    full_name: str
    unit: str
    ref_range: str
    ref_range_male: str
    ref_range_female: str
    category: str
    description: str

@dataclass
class AffectsEdge:
    nutrient: str
    direction: str
    strength: str
    mechanism: str
    dose: str
    timeframe: str
    evidence: str
    source: str
    pmid: str

@dataclass
class MetabolicLink:
    biomarker: str
    pathway: str
    direction: str
    mechanism: str


# ─── Biomarker Lookup ────────────────────────────────────────────────────────

def lookup_biomarker(name: str) -> BiomarkerInfo | None:
    """Find a biomarker by name. Tries fulltext search, then exact match."""
    def _query():
        with get_session() as s:
            # Fulltext search first
            r = s.run("""
                CALL db.index.fulltext.queryNodes('biomarker_search', $q)
                YIELD node, score WHERE score > 0.3
                RETURN node.loinc_code AS loinc, node.name AS name,
                       node.full_name AS full_name, node.unit AS unit,
                       node.ref_range_general AS ref,
                       node.ref_range_male AS ref_m, node.ref_range_female AS ref_f,
                       node.category AS cat, node.what_it_measures AS desc
                LIMIT 1
            """, {"q": name})
            rec = r.single()

            if not rec:
                # Fallback: exact name match
                r = s.run("""
                    MATCH (b:Biomarker)
                    WHERE toLower(b.name) = toLower($name)
                       OR toLower(b.full_name) = toLower($name)
                    RETURN b.loinc_code AS loinc, b.name AS name,
                           b.full_name AS full_name, b.unit AS unit,
                           b.ref_range_general AS ref,
                           b.ref_range_male AS ref_m, b.ref_range_female AS ref_f,
                           b.category AS cat, b.what_it_measures AS desc
                    LIMIT 1
                """, {"name": name})
                rec = r.single()

            if not rec:
                return None

            return BiomarkerInfo(
                loinc=rec["loinc"], name=rec["name"], full_name=rec["full_name"] or rec["name"],
                unit=rec["unit"] or "", ref_range=rec["ref"] or "",
                ref_range_male=rec["ref_m"] or "", ref_range_female=rec["ref_f"] or "",
                category=rec["cat"] or "unknown", description=rec["desc"] or "",
            )

    return _retry(_query)


def lookup_biomarker_by_loinc(loinc: str) -> BiomarkerInfo | None:
    """Find a biomarker by LOINC code directly."""
    def _query():
        with get_session() as s:
            r = s.run("""
                MATCH (b:Biomarker {loinc_code: $loinc})
                RETURN b.loinc_code AS loinc, b.name AS name,
                       b.full_name AS full_name, b.unit AS unit,
                       b.ref_range_general AS ref,
                       b.ref_range_male AS ref_m, b.ref_range_female AS ref_f,
                       b.category AS cat, b.what_it_measures AS desc
            """, {"loinc": loinc})
            rec = r.single()
            if not rec:
                return None
            return BiomarkerInfo(
                loinc=rec["loinc"], name=rec["name"], full_name=rec["full_name"] or rec["name"],
                unit=rec["unit"] or "", ref_range=rec["ref"] or "",
                ref_range_male=rec["ref_m"] or "", ref_range_female=rec["ref_f"] or "",
                category=rec["cat"] or "unknown", description=rec["desc"] or "",
            )

    return _retry(_query)


# ─── AFFECTS Edges ───────────────────────────────────────────────────────────

def get_affects(loinc: str, min_evidence: str = "B") -> list[AffectsEdge]:
    """Get all Nutrient → AFFECTS → Biomarker edges for a LOINC code.
    Handles LOINC aliasing automatically.
    Returns ALL directions (the LLM decides what's relevant)."""

    evidence_filter = {
        "A": ["A"],
        "B": ["A", "B"],
        "C": ["A", "B", "C"],
        "D": ["A", "B", "C", "D"],
    }.get(min_evidence, ["A", "B"])

    # Try primary LOINC + any aliases
    loincs_to_try = [loinc]
    if loinc in LOINC_ALIASES:
        loincs_to_try.append(LOINC_ALIASES[loinc])

    for code in loincs_to_try:
        def _query(c=code):
            with get_session() as s:
                r = s.run("""
                    MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
                    WHERE r.evidence_level IN $evidence
                    RETURN n.name AS nutrient, r.direction AS direction,
                           r.strength AS strength, r.mechanism AS mechanism,
                           r.dose_for_effect AS dose, r.time_to_effect AS time,
                           r.evidence_level AS evidence, r.source AS source,
                           r.pmid AS pmid
                    ORDER BY CASE r.strength WHEN 'strong' THEN 1
                             WHEN 'moderate' THEN 2 ELSE 3 END
                    LIMIT 10
                """, {"loinc": c, "evidence": evidence_filter})
                return [AffectsEdge(
                    nutrient=rec["nutrient"], direction=rec["direction"],
                    strength=rec["strength"], mechanism=rec["mechanism"],
                    dose=rec["dose"] or "", timeframe=rec["time"] or "",
                    evidence=rec["evidence"], source=rec["source"] or "",
                    pmid=rec["pmid"] or "",
                ) for rec in r]

        results = _retry(_query)
        if results:
            return results

    return []


# ─── Metabolic Links ────────────────────────────────────────────────────────

def get_metabolic_links(loinc: str, limit: int = 5) -> list[MetabolicLink]:
    """Get biomarkers metabolically linked to the given LOINC code."""
    def _query():
        with get_session() as s:
            r = s.run("""
                MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(l:Biomarker)
                RETURN l.name AS biomarker, r.pathway AS pathway,
                       r.direction AS direction, r.mechanism AS mechanism
                LIMIT $limit
            """, {"loinc": loinc, "limit": limit})
            return [MetabolicLink(
                biomarker=rec["biomarker"], pathway=rec["pathway"] or "",
                direction=rec["direction"] or "", mechanism=rec["mechanism"] or "",
            ) for rec in r]

    return _retry(_query)


# ─── Food/Nutrient Lookups ───────────────────────────────────────────────────

def search_food(query: str, limit: int = 10) -> list[dict]:
    """Search for foods by name. Returns fdc_id, name, food_group."""
    def _query():
        with get_session() as s:
            r = s.run("""
                CALL db.index.fulltext.queryNodes('food_search', $q)
                YIELD node, score WHERE score > 0.3
                RETURN node.fdc_id AS fdc_id, node.name AS name,
                       node.food_group AS food_group, score
                LIMIT $limit
            """, {"q": query, "limit": limit})
            return [dict(rec) for rec in r]

    return _retry(_query)


def get_food_nutrients(fdc_id: int, limit: int = 30) -> list[dict]:
    """Get nutrient content for a food. Returns nutrient name, amount per 100g, unit."""
    def _query():
        with get_session() as s:
            r = s.run("""
                MATCH (f:Food {fdc_id: $fdc_id})-[r:CONTAINS]->(n:Nutrient)
                WHERE r.amount_per_100g > 0
                RETURN n.name AS nutrient, n.usda_id AS usda_id,
                       r.amount_per_100g AS amount, n.unit AS unit
                ORDER BY r.amount_per_100g DESC
                LIMIT $limit
            """, {"fdc_id": fdc_id, "limit": limit})
            return [dict(rec) for rec in r]

    return _retry(_query)


# ─── Patient Data ────────────────────────────────────────────────────────────

def add_lab_result(user_id: str, loinc: str, value: float, unit: str,
                   date: str, source: str = "lab_upload", report_id: str = None):
    """Add a lab result for a patient, linked to the Biomarker node."""
    def _query():
        with get_session() as s:
            s.run("""
                MATCH (b:Biomarker {loinc_code: $loinc})
                MERGE (p:Patient {user_id: $uid})
                CREATE (p)-[:HAS_RESULT {
                    value: $value, unit: $unit, date: date($date),
                    source: $source, report_id: $report_id
                }]->(b)
            """, {"uid": user_id, "loinc": loinc, "value": value, "unit": unit,
                  "date": date, "source": source, "report_id": report_id})

    _retry(_query)


def add_food_log(user_id: str, fdc_id: int, amount_g: float,
                 meal_type: str, date: str):
    """Log a food entry for a patient, linked to the Food node."""
    def _query():
        with get_session() as s:
            s.run("""
                MATCH (f:Food {fdc_id: $fdc_id})
                MERGE (p:Patient {user_id: $uid})
                CREATE (p)-[:ATE {
                    date: date($date), amount_g: $amount_g,
                    meal_type: $meal_type, source: 'manual_entry'
                }]->(f)
            """, {"uid": user_id, "fdc_id": fdc_id, "amount_g": amount_g,
                  "meal_type": meal_type, "date": date})

    _retry(_query)


def get_patient_lab_history(user_id: str, loinc: str = None, limit: int = 20) -> list[dict]:
    """Get a patient's lab result history."""
    def _query():
        with get_session() as s:
            if loinc:
                r = s.run("""
                    MATCH (p:Patient {user_id: $uid})-[r:HAS_RESULT]->(b:Biomarker {loinc_code: $loinc})
                    RETURN b.name AS biomarker, r.value AS value, r.unit AS unit,
                           r.date AS date, r.source AS source
                    ORDER BY r.date DESC
                    LIMIT $limit
                """, {"uid": user_id, "loinc": loinc, "limit": limit})
            else:
                r = s.run("""
                    MATCH (p:Patient {user_id: $uid})-[r:HAS_RESULT]->(b:Biomarker)
                    RETURN b.name AS biomarker, b.loinc_code AS loinc,
                           r.value AS value, r.unit AS unit,
                           r.date AS date, r.source AS source
                    ORDER BY r.date DESC
                    LIMIT $limit
                """, {"uid": user_id, "limit": limit})
            return [dict(rec) for rec in r]

    return _retry(_query)


def get_patient_food_history(user_id: str, days_back: int = 7, limit: int = 50) -> list[dict]:
    """Get a patient's recent food log."""
    def _query():
        with get_session() as s:
            r = s.run("""
                MATCH (p:Patient {user_id: $uid})-[r:ATE]->(f:Food)
                WHERE r.date >= date() - duration({days: $days})
                RETURN f.name AS food, f.fdc_id AS fdc_id,
                       r.amount_g AS amount_g, r.meal_type AS meal_type,
                       r.date AS date
                ORDER BY r.date DESC
                LIMIT $limit
            """, {"uid": user_id, "days": days_back, "limit": limit})
            return [dict(rec) for rec in r]

    return _retry(_query)


# ─── Full Panel Context Builder ──────────────────────────────────────────────

def build_panel_context(raw_labs: dict[str, float]) -> str:
    """
    The canonical way to build KG context for a blood panel.
    Maps all labs, retrieves all KG data, returns one formatted string
    ready to be sent to the LLM.
    """
    sections = []
    unmapped = []

    for lab_name, value in raw_labs.items():
        bio = lookup_biomarker(lab_name)
        if not bio:
            unmapped.append(lab_name)
            sections.append(f"\n{lab_name}: {value} (not in our database)")
            continue

        entry = [f"\n--- {bio.full_name} ---"]
        entry.append(f"Value: {value} {bio.unit}")
        if bio.ref_range:
            entry.append(f"Reference range: {bio.ref_range}")
        if bio.ref_range_male and bio.ref_range_male != bio.ref_range:
            entry.append(f"Male reference: {bio.ref_range_male}")
        if bio.ref_range_female and bio.ref_range_female != bio.ref_range:
            entry.append(f"Female reference: {bio.ref_range_female}")
        if bio.description:
            entry.append(f"What it measures: {bio.description}")

        # AFFECTS edges (nutritional data)
        affects = get_affects(bio.loinc)
        if affects:
            entry.append("Nutritional factors (evidence-graded):")
            for a in affects:
                entry.append(f"  • {a.nutrient} → {a.direction} ({a.strength}) [Evidence: {a.evidence}]")
                entry.append(f"    Mechanism: {a.mechanism}")
                entry.append(f"    Dose: {a.dose} | Time: {a.timeframe}")

        # Metabolic links
        links = get_metabolic_links(bio.loinc)
        if links:
            link_strs = [f"{l.biomarker} ({l.pathway}: {l.mechanism})" for l in links]
            entry.append(f"Metabolically linked to: {'; '.join(link_strs)}")

        sections.append("\n".join(entry))

    context = "\n".join(sections)
    return context, unmapped


# ─── KG Stats ────────────────────────────────────────────────────────────────

def get_stats() -> dict:
    """Get current KG node and edge counts."""
    def _query():
        with get_session() as s:
            stats = {}
            for label in ["Biomarker", "Nutrient", "Food", "Patient"]:
                r = s.run(f"MATCH (n:{label}) RETURN count(n) AS c")
                stats[label] = r.single()["c"]
            for rel in ["CONTAINS", "AFFECTS", "METABOLICALLY_LINKED", "HAS_RESULT", "ATE"]:
                r = s.run(f"MATCH ()-[r:{rel}]-() RETURN count(r) AS c")
                stats[rel] = r.single()["c"]
            return stats

    return _retry(_query)
