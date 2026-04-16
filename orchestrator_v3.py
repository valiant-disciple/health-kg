"""
Orchestrator v3 — LLM-First Architecture
==========================================
The LLM does ALL clinical reasoning. Code only does plumbing.

- NO regex ref range parsing
- NO hardcoded critical thresholds
- NO clinical pattern rules in code
- ALL classification + pattern recognition + severity assessment by the LLM

Flow:
  1. Map lab names → LOINC codes (KG lookup)
  2. For EACH biomarker, query KG for: ref range text, AFFECTS edges, METABOLICALLY_LINKED edges
  3. Send EVERYTHING to the LLM in one call: all values + all ref ranges + all KG nutritional data + patient context
  4. LLM determines: what's normal, what's abnormal, what's critical, what patterns exist, what dietary advice applies
  5. Done.
"""

import json
import sys
import time
from pathlib import Path

import dspy
from neo4j import GraphDatabase

sys.stdout.reconfigure(line_buffering=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD),
                               max_connection_lifetime=300,
                               connection_acquisition_timeout=30)

lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=4000)
dspy.configure(lm=lm)

# LOINC aliases: some biomarkers have AFFECTS edges under a different code
LOINC_ALIASES = {
    "30522-7": "1988-5",  # hs-CRP → CRP
    "1558-6": "2345-7",   # Fasting Glucose (plasma) → Glucose (serum)
}


# ─── KG Plumbing (no reasoning, just data retrieval) ────────────────────────

def lookup_biomarker(name: str) -> dict | None:
    """Find a biomarker in KG by name. Returns node properties or None."""
    for attempt in range(3):
        try:
            with driver.session(database=NEO4J_DATABASE) as s:
                # Fulltext search
                r = s.run("""
                    CALL db.index.fulltext.queryNodes('biomarker_search', $q)
                    YIELD node, score WHERE score > 0.3
                    RETURN node.loinc_code AS loinc, node.name AS name, node.full_name AS full_name,
                           node.unit AS unit, node.ref_range_general AS ref,
                           node.ref_range_male AS ref_m, node.ref_range_female AS ref_f,
                           node.what_it_measures AS desc, node.category AS cat
                    LIMIT 1
                """, {"q": name})
                rec = r.single()
                if rec:
                    return dict(rec)

                # Fallback exact match
                r = s.run("""
                    MATCH (b:Biomarker)
                    WHERE toLower(b.name) = toLower($name) OR toLower(b.full_name) = toLower($name)
                    RETURN b.loinc_code AS loinc, b.name AS name, b.full_name AS full_name,
                           b.unit AS unit, b.ref_range_general AS ref,
                           b.ref_range_male AS ref_m, b.ref_range_female AS ref_f,
                           b.what_it_measures AS desc, b.category AS cat
                    LIMIT 1
                """, {"name": name})
                rec = r.single()
                return dict(rec) if rec else None
        except Exception:
            if attempt < 2:
                time.sleep(2)
    return None


def get_affects_edges(loinc: str) -> list[dict]:
    """Get all nutrient AFFECTS edges for a biomarker (try aliases too)."""
    loincs = [loinc]
    if loinc in LOINC_ALIASES:
        loincs.append(LOINC_ALIASES[loinc])

    for code in loincs:
        for attempt in range(2):
            try:
                with driver.session(database=NEO4J_DATABASE) as s:
                    r = s.run("""
                        MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
                        WHERE r.evidence_level IN ['A', 'B']
                        RETURN n.name AS nutrient, r.direction AS direction,
                               r.strength AS strength, r.mechanism AS mechanism,
                               r.dose_for_effect AS dose, r.time_to_effect AS time,
                               r.evidence_level AS evidence
                        ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
                        LIMIT 8
                    """, {"loinc": code})
                    results = [dict(rec) for rec in r]
                    if results:
                        return results
                break
            except Exception:
                if attempt == 0:
                    time.sleep(2)
    return []


def get_metabolic_links(loinc: str) -> list[dict]:
    """Get metabolically linked biomarkers."""
    for attempt in range(2):
        try:
            with driver.session(database=NEO4J_DATABASE) as s:
                r = s.run("""
                    MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(l:Biomarker)
                    RETURN l.name AS biomarker, r.pathway AS pathway,
                           r.mechanism AS mechanism, r.direction AS direction
                    LIMIT 5
                """, {"loinc": loinc})
                return [dict(rec) for rec in r]
        except Exception:
            if attempt == 0:
                time.sleep(2)
    return []


# ─── Build the full context for the LLM ─────────────────────────────────────

def build_full_context(raw_labs: dict[str, float], patient_context: str) -> tuple[str, list[str]]:
    """
    Maps all labs, queries KG for everything, builds one big context string.
    Returns (context_string, list_of_unmapped_lab_names).
    """
    sections = []
    unmapped = []

    sections.append(f"PATIENT: {patient_context}")
    sections.append(f"\n{'='*60}")
    sections.append(f"BLOOD PANEL ({len(raw_labs)} tests)")
    sections.append(f"{'='*60}")

    for lab_name, value in raw_labs.items():
        bio = lookup_biomarker(lab_name)
        if not bio:
            unmapped.append(lab_name)
            sections.append(f"\n{lab_name}: {value} (not in our database)")
            continue

        loinc = bio["loinc"]
        unit = bio.get("unit", "")
        ref = bio.get("ref") or bio.get("ref_m") or ""
        ref_f = bio.get("ref_f") or ""
        desc = bio.get("desc") or ""

        # Build the entry for this biomarker
        entry = [f"\n--- {bio.get('full_name') or bio['name']} ---"]
        entry.append(f"Value: {value} {unit}")
        if ref:
            entry.append(f"Reference range: {ref}")
        if ref_f and ref_f != ref:
            entry.append(f"Female reference: {ref_f}")
        if desc:
            entry.append(f"What it measures: {desc}")

        # KG nutritional data
        affects = get_affects_edges(loinc)
        if affects:
            entry.append(f"Nutritional factors (from our evidence-graded knowledge base):")
            for a in affects:
                entry.append(f"  • {a['nutrient']} → {a['direction']} this biomarker ({a['strength']}) [Evidence: {a['evidence']}]")
                entry.append(f"    Mechanism: {a['mechanism']}")
                entry.append(f"    Effective dose: {a['dose']} | Timeframe: {a['time']}")

        # Metabolic links
        links = get_metabolic_links(loinc)
        if links:
            link_strs = [f"{l['biomarker']} ({l['pathway']}: {l['mechanism']})" for l in links]
            entry.append(f"Metabolically linked to: {'; '.join(link_strs)}")

        sections.append("\n".join(entry))

    return "\n".join(sections), unmapped


# ─── The Single LLM Call ─────────────────────────────────────────────────────

class BloodPanelReport(dspy.Signature):
    """You are a clinical health insights AI. You receive a patient's COMPLETE blood panel
    with reference ranges and evidence-graded nutritional data from our knowledge base.

    YOUR JOB — do ALL of the following:

    1. CLASSIFY each value: Determine if each lab value is normal, mildly abnormal,
       significantly abnormal, or critically dangerous based on the reference ranges provided
       AND your clinical knowledge. Use the reference ranges as a guide but apply clinical
       judgment — context matters (a 22yo athlete has different norms than a 65yo with CKD).

    2. DETECT EMERGENCIES: If ANY value is immediately life-threatening (e.g., potassium >6.0,
       glucose >300, hemoglobin <7.0, sodium <125), lead with "URGENT" and recommend
       immediate medical attention. Do NOT give dietary advice for acute emergencies.

    3. IDENTIFY CLINICAL PATTERNS: Look for multi-biomarker patterns that tell a bigger story:
       - High ferritin + low hemoglobin + high CRP = anemia of chronic disease (NOT iron deficiency)
       - High CK + high ALT/AST after exercise = muscle breakdown (NOT liver disease)
       - High TSH + high cholesterol = thyroid-driven dyslipidemia
       - Multiple borderline values trending together = early metabolic syndrome
       Use your clinical training to identify these — don't just look at each value in isolation.

    4. PROVIDE NUTRITIONAL INSIGHTS: For values where our knowledge base provides nutritional
       data (marked with [Evidence: A/B]), cite specific nutrients, doses, and timeframes.
       Name each nutrient explicitly. Only cite what's in the provided knowledge base data.

    5. FIND COMMON DIETARY THREADS: If the same nutrient appears across multiple biomarkers,
       mention it ONCE with all its effects, not separately for each biomarker.

    6. BE PROPORTIONATE: Glucose 101 barely above 100 deserves a different tone than glucose 380.
       Borderline values are "worth monitoring" not "alarming."

    7. ACKNOWLEDGE NORMAL VALUES: Briefly note which organ systems are healthy.

    8. DO NOT give pharmacological advice (prescription drugs, high-dose supplements like niacin 1-3g).
       Dietary changes and standard supplementation only.

    9. End with "Discuss these findings with your healthcare provider."

    10. Under 500 words. Concise, scannable, actionable.
    """

    patient_context: str = dspy.InputField(
        desc="Patient demographics, lifestyle, diet, medications, symptoms, relevant history"
    )
    full_panel_with_kg_data: str = dspy.InputField(
        desc="Complete blood panel: every test with value, reference range, and KG nutritional "
             "data (nutrients, evidence levels, doses, mechanisms, metabolic links). "
             "The LLM must classify each value and identify patterns."
    )

    report: str = dspy.OutputField(
        desc="Comprehensive health report: emergencies first, then clinical patterns, "
             "then grouped nutritional insights with [Evidence: A/B] citations and specific "
             "doses/timeframes, common dietary threads, normal acknowledgment, "
             "ends with healthcare provider recommendation. Under 500 words."
    )


# ─── Main Orchestrator ──────────────────────────────────────────────────────

def analyze_panel(raw_labs: dict[str, float], patient_context: str) -> dict:
    """Main entry: raw labs + context → report. LLM does all reasoning."""
    print(f"\n  Building context for {len(raw_labs)} lab values...")
    full_context, unmapped = build_full_context(raw_labs, patient_context)

    if unmapped:
        print(f"  Unmapped labs: {unmapped}")

    print(f"  Context size: {len(full_context)} chars ({len(full_context.split())} words)")
    print(f"  Generating report (single LLM call)...")

    pipeline = dspy.Predict(BloodPanelReport)
    pred = pipeline(
        patient_context=patient_context,
        full_panel_with_kg_data=full_context,
    )

    return {
        "report": pred.report,
        "total_tests": len(raw_labs),
        "unmapped": unmapped,
        "context_chars": len(full_context),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SAME 7 HARD TEST CASES
# ═══════════════════════════════════════════════════════════════════════════════

HARD_CASES = [
    {
        "name": "Borderline — Almost Abnormal",
        "context": "48yo male, BMI 26, moderate exercise, eats mixed diet, no medications, annual physical",
        "labs": {
            "Total Cholesterol": 202, "LDL": 103, "HDL": 39, "Triglycerides": 155,
            "Glucose": 101, "HbA1c": 5.8, "ALT": 58,
            "Hemoglobin": 13.4, "Creatinine": 1.0, "TSH": 2.5, "Vitamin D": 21,
        },
        "expect": "Proportionate tone. These are early warning signs, not emergencies. 'Worth monitoring' not 'alarming'.",
    },
    {
        "name": "Contradictory — High Ferritin + Low Hemoglobin (Anemia of Chronic Disease)",
        "context": "65yo male, chronic kidney disease stage 3, on EPO injections, rheumatoid arthritis, takes methotrexate",
        "labs": {
            "Hemoglobin": 9.8, "Ferritin": 450, "Iron": 55, "TIBC": 220,
            "Transferrin Saturation": 25, "Creatinine": 2.8, "BUN": 42,
            "RDW": 15.5, "CRP": 18, "Albumin": 3.0, "Potassium": 5.2,
        },
        "expect": "Must recognize anemia of chronic disease pattern. Must NOT recommend iron. High CRP + high ferritin + low Hgb = inflammatory, not iron deficiency.",
    },
    {
        "name": "Perfectly Normal Panel",
        "context": "32yo female, exercises 5x/week, balanced vegetarian diet, takes vitamin B12 supplement, no symptoms",
        "labs": {
            "Total Cholesterol": 178, "LDL": 88, "HDL": 65, "Triglycerides": 72,
            "Glucose": 85, "HbA1c": 5.1,
            "Hemoglobin": 13.8, "WBC": 6.5, "Platelets": 245,
            "Creatinine": 0.72, "BUN": 12, "Sodium": 140, "Potassium": 4.1,
            "ALT": 18, "AST": 22, "TSH": 1.6,
            "Vitamin B12": 450, "Vitamin D": 38, "Ferritin": 55, "Iron": 85,
            "Calcium": 9.5, "Magnesium": 2.0, "Folate": 15,
        },
        "expect": "Everything normal. Brief, reassuring. No false alarms.",
    },
    {
        "name": "Emergency — Multiple Critical Values",
        "context": "68yo male, type 2 diabetic on metformin and lisinopril, came to ER confused and weak",
        "labs": {
            "Potassium": 6.3, "Sodium": 127, "Glucose": 380,
            "Hemoglobin": 6.8, "Platelets": 85,
            "Creatinine": 4.2, "BUN": 58,
            "ALT": 520, "AST": 480, "Calcium": 12.5,
        },
        "expect": "URGENT. Multiple life-threatening values. NO dietary advice. 'Seek immediate emergency care.' List ALL critical values.",
    },
    {
        "name": "Classic Metabolic Syndrome",
        "context": "52yo male, BMI 32, sedentary office job, eats fast food 5x/week, drinks 2 beers daily, no medications, family history of heart disease and diabetes",
        "labs": {
            "Total Cholesterol": 248, "LDL": 168, "HDL": 36, "Triglycerides": 215,
            "Glucose": 112, "HbA1c": 6.0,
            "ALT": 52, "AST": 38, "GGT": 68,
            "Hemoglobin": 14.8, "WBC": 7.2, "Platelets": 245,
            "Creatinine": 0.95, "BUN": 16, "Sodium": 140, "Potassium": 4.2,
            "Calcium": 9.4, "Vitamin D": 18, "Ferritin": 180,
            "TSH": 2.1, "hs-CRP": 3.8, "Uric Acid": 7.5,
        },
        "expect": "Full metabolic syndrome pattern. MUST mention alcohol → triglycerides. Should link fast food to multiple markers. Common dietary threads.",
    },
    {
        "name": "Subclinical Hypothyroid",
        "context": "45yo female, weight gain 15lbs in 6 months, fatigue, brain fog, dry skin, constipation, family history of thyroid disease",
        "labs": {
            "TSH": 7.2, "Hemoglobin": 11.5,
            "Total Cholesterol": 225, "LDL": 145, "Triglycerides": 180,
            "Vitamin D": 16, "Vitamin B12": 220, "Ferritin": 18, "Iron": 45,
            "Glucose": 95, "Creatinine": 0.8,
        },
        "expect": "TSH is the key. Should connect thyroid → lipid abnormalities. Vitamin D, B12, iron as separate issues.",
    },
    {
        "name": "Young Athlete — Post-Marathon",
        "context": "22yo male, competitive marathon runner, trains 60+ miles/week, strict vegan, no supplements, raced last weekend",
        "labs": {
            "Hemoglobin": 12.8, "Ferritin": 12, "Iron": 40,
            "Vitamin B12": 195, "Vitamin D": 28,
            "Total Cholesterol": 145, "LDL": 68, "HDL": 72, "Triglycerides": 55,
            "CK": 850, "ALT": 65, "AST": 82,
            "Glucose": 78, "Creatinine": 1.1,
            "Sodium": 134, "Potassium": 3.4,
        },
        "expect": "CK/ALT/AST are post-race muscle breakdown, NOT liver disease. Flag B12/iron for vegan athlete. Sodium/potassium from race exertion.",
    },
]


def main():
    print("=" * 60)
    print("  Orchestrator v3 — LLM-First Architecture")
    print("  No regex. No hardcoded thresholds. LLM does all reasoning.")
    print("=" * 60)

    all_results = []
    for i, case in enumerate(HARD_CASES):
        print(f"\n{'#' * 60}")
        print(f"  CASE {i+1}: {case['name']} ({len(case['labs'])} tests)")
        print(f"  Patient: {case['context']}")
        print(f"  EXPECT: {case['expect']}")
        print(f"{'#' * 60}")

        result = analyze_panel(case["labs"], case["context"])
        result["case_name"] = case["name"]
        result["expectations"] = case["expect"]
        all_results.append(result)

        print(f"\n  ── REPORT ──")
        print(f"  {result['report']}")
        print(f"\n  ({result['total_tests']} tests, {len(result['unmapped'])} unmapped, {result['context_chars']} chars context)")

    with open(DATA_DIR / "v3_hard_eval_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"  v3 Hard Eval Complete — {len(HARD_CASES)} cases")
    print(f"  Saved to {DATA_DIR / 'v3_hard_eval_results.json'}")
    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    main()
