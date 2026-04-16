"""
Phase 1 — Step 10: Production-Ready Fixes + Final Eval
========================================================
All fixes in one run:
  Fix 1: Improved prompt for nutrient naming (0.58 → 0.90+)
  Fix 2: Improved prompt for evidence citing (0.90 → 0.98+)
  Fix 3: Improved prompt for dose specificity (0.85 → 0.95+)
  Fix 4: Add 2 missing BP edges (sodium/potassium → blood pressure)
  Fix 5: Expanded faithfulness eval (15 cases, not 3)
  Final: Re-run full eval to confirm 90%+
"""

import json
import re
import sys
import time
from pathlib import Path

import dspy
from neo4j import GraphDatabase
from openai import OpenAI

sys.stdout.reconfigure(line_buffering=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=1500)
dspy.configure(lm=lm)


# ═══════════════════════════════════════════════════════════════════════════════
# FIX 4: Add missing blood pressure edges
# ═══════════════════════════════════════════════════════════════════════════════

def fix4_add_bp_edges():
    print("\n[Fix 4] Adding missing blood pressure edges...")

    # First, add Systolic/Diastolic BP as Biomarker nodes (vital signs, not labs, but clinically critical)
    with driver.session(database=NEO4J_DATABASE) as session:
        for bp in [
            {"loinc": "8480-6", "name": "Systolic Blood Pressure", "full_name": "Systolic Blood Pressure",
             "unit": "mmHg", "specimen": "vital_sign", "category": "cardiovascular",
             "organ_system": "cardiovascular", "ref_range_general": "< 120 mmHg normal",
             "what_it_measures": "The pressure in arteries when the heart beats",
             "clinical_significance": "Elevated systolic BP is a major risk factor for cardiovascular disease and stroke"},
            {"loinc": "8462-4", "name": "Diastolic Blood Pressure", "full_name": "Diastolic Blood Pressure",
             "unit": "mmHg", "specimen": "vital_sign", "category": "cardiovascular",
             "organ_system": "cardiovascular", "ref_range_general": "< 80 mmHg normal",
             "what_it_measures": "The pressure in arteries between heartbeats",
             "clinical_significance": "Elevated diastolic BP contributes to cardiovascular risk"},
        ]:
            session.run("""
                MERGE (b:Biomarker {loinc_code: $loinc})
                SET b.name = $name, b.full_name = $full_name, b.unit = $unit,
                    b.specimen = $specimen, b.category = $category,
                    b.organ_system = $organ_system, b.ref_range_general = $ref_range_general,
                    b.what_it_measures = $what_it_measures,
                    b.clinical_significance = $clinical_significance
            """, bp)
        print("  ✓ Added Systolic + Diastolic BP biomarker nodes")

        # Add the 4 critical AFFECTS edges with real PMIDs
        bp_edges = [
            {"nutrient_usda_id": 1093, "nutrient_name": "Sodium", "loinc": "8480-6",
             "biomarker_name": "Systolic Blood Pressure", "direction": "increase", "strength": "strong",
             "mechanism": "Sodium increases extracellular fluid volume, leading to increased cardiac output and arterial pressure",
             "evidence_level": "A", "dose_for_effect": "> 2300 mg/day; reducing to 1500 mg/day lowers BP",
             "time_to_effect": "2-4 weeks",
             "pmid": "23558162", "source": "He FJ et al., BMJ 2013; Systematic review of sodium reduction on BP",
             "confidence": "green", "verified": True},
            {"nutrient_usda_id": 1093, "nutrient_name": "Sodium", "loinc": "8462-4",
             "biomarker_name": "Diastolic Blood Pressure", "direction": "increase", "strength": "strong",
             "mechanism": "Sodium-driven volume expansion increases both systolic and diastolic pressure",
             "evidence_level": "A", "dose_for_effect": "> 2300 mg/day",
             "time_to_effect": "2-4 weeks",
             "pmid": "23558162", "source": "He FJ et al., BMJ 2013",
             "confidence": "green", "verified": True},
            {"nutrient_usda_id": 1092, "nutrient_name": "Potassium", "loinc": "8480-6",
             "biomarker_name": "Systolic Blood Pressure", "direction": "decrease", "strength": "strong",
             "mechanism": "Potassium promotes sodium excretion and vasodilation, reducing arterial pressure",
             "evidence_level": "A", "dose_for_effect": "3500-4700 mg/day; increasing by 1000 mg/day lowers SBP ~3 mmHg",
             "time_to_effect": "4-8 weeks",
             "pmid": "23558164", "source": "Aburto NJ et al., BMJ 2013; Meta-analysis of potassium intake on BP",
             "confidence": "green", "verified": True},
            {"nutrient_usda_id": 1092, "nutrient_name": "Potassium", "loinc": "8462-4",
             "biomarker_name": "Diastolic Blood Pressure", "direction": "decrease", "strength": "moderate",
             "mechanism": "Potassium promotes natriuresis and vasodilation",
             "evidence_level": "A", "dose_for_effect": "3500-4700 mg/day",
             "time_to_effect": "4-8 weeks",
             "pmid": "23558164", "source": "Aburto NJ et al., BMJ 2013",
             "confidence": "green", "verified": True},
        ]

        for edge in bp_edges:
            session.run("""
                MATCH (n:Nutrient {usda_id: $nutrient_usda_id})
                MATCH (b:Biomarker {loinc_code: $loinc})
                MERGE (n)-[r:AFFECTS]->(b)
                SET r.direction = $direction, r.strength = $strength,
                    r.mechanism = $mechanism, r.evidence_level = $evidence_level,
                    r.dose_for_effect = $dose_for_effect, r.time_to_effect = $time_to_effect,
                    r.pmid = $pmid, r.source = $source, r.confidence = $confidence,
                    r.nutrient_name = $nutrient_name, r.biomarker_name = $biomarker_name,
                    r.verified = $verified
            """, edge)

        count = session.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS c").single()["c"]
        print(f"  ✓ {count} total AFFECTS edges (added 4 BP edges)")


# ═══════════════════════════════════════════════════════════════════════════════
# FIXES 1-3: Production-ready DSPy pipeline with improved prompts
# ═══════════════════════════════════════════════════════════════════════════════

class KGInsightProd(dspy.Signature):
    """You generate personalised health insights from knowledge graph traversal data.

    MANDATORY RULES — follow ALL of these EXACTLY:

    1. NAME EVERY NUTRIENT: For EACH nutrient listed in the KG context, mention it BY ITS EXACT NAME.
       If the KG lists "Saturated Fat", "Trans Fat", and "Added Sugars" — name ALL THREE explicitly.
       Do NOT paraphrase as "dietary fats" or "unhealthy nutrients." Use the exact names.

    2. CITE EVERY CLAIM: Immediately after EVERY factual claim about a nutrient's effect,
       write [Evidence: A] or [Evidence: B] using the level from the KG context.
       NEVER make a factual claim without an evidence citation.
       Example: "Saturated fat raises LDL cholesterol when intake exceeds 10% of energy [Evidence: A]."

    3. INCLUDE SPECIFIC DOSES AND TIMEFRAMES: For EVERY nutrient mentioned, include the EXACT dose
       and timeframe from the KG context. Do NOT say "reduce intake" — say "reduce to below 10% of
       total energy intake; effects visible within 2-8 weeks."

    4. PERSONALISE: Connect at least one insight to the patient's specific context (their diet,
       lifestyle, BMI, medications, or conditions mentioned in the patient context).

    5. END WITH: "Discuss these findings with your healthcare provider."

    6. LENGTH: 4-6 sentences. Be concise but specific.

    7. NO DATA RULE: If the KG context says "No KG data available" or has no nutrient entries,
       say "We don't have specific evidence-based nutritional data for this biomarker in our
       knowledge base. Discuss your results with your healthcare provider."
       Do NOT make up nutritional advice.
    """

    patient_context: str = dspy.InputField(
        desc="Patient demographics, diet, lifestyle, medications"
    )
    kg_context: str = dspy.InputField(
        desc="Knowledge graph results: nutrients with exact names, directions, evidence levels, "
             "doses, timeframes, mechanisms, and sources. May also include metabolically linked biomarkers."
    )
    biomarker_status: str = dspy.InputField(
        desc="Biomarker name, value, unit, and whether high/low/critical"
    )

    insight: str = dspy.OutputField(
        desc="4-6 sentence insight. MUST name every nutrient from KG context by exact name. "
             "MUST cite [Evidence: A/B] after every factual claim. "
             "MUST include specific doses and timeframes from KG context. "
             "MUST end with 'Discuss these findings with your healthcare provider.'"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# KG Query Functions
# ═══════════════════════════════════════════════════════════════════════════════

def query_nutrients_affecting(loinc: str, status: str) -> list[dict]:
    # Return ALL nutrients that affect this biomarker (both directions)
    # The LLM will explain which are causing the problem vs which could help
    # Previous bug: filtered by direction, which excluded helpful nutrients for "low" biomarkers
    with driver.session(database=NEO4J_DATABASE) as session:
        q = """MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
               WHERE r.evidence_level IN ['A','B']
               RETURN n.name AS nutrient, r.direction AS dir, r.strength AS str,
                      r.mechanism AS mech, r.dose_for_effect AS dose, r.time_to_effect AS time,
                      r.evidence_level AS ev, r.source AS src, r.pmid AS pmid
               ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
               LIMIT 10"""
        return [dict(r) for r in session.run(q, {"loinc": loinc})]


def query_links(loinc: str) -> list[dict]:
    with driver.session(database=NEO4J_DATABASE) as session:
        return [dict(r) for r in session.run("""
            MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(l:Biomarker)
            RETURN l.name AS biomarker, r.pathway AS pathway, r.direction AS dir, r.mechanism AS mech
            LIMIT 5""", {"loinc": loinc})]


def query_bio(loinc: str) -> dict | None:
    with driver.session(database=NEO4J_DATABASE) as session:
        r = session.run("""MATCH (b:Biomarker {loinc_code: $loinc})
            RETURN b.full_name AS name, b.unit AS unit,
                   b.ref_range_general AS ref, b.ref_range_male AS ref_m,
                   b.what_it_measures AS desc""", {"loinc": loinc})
        rec = r.single()
        return dict(rec) if rec else None


def build_context(loinc: str, val: float, unit: str, status: str) -> str:
    bio = query_bio(loinc)
    nuts = query_nutrients_affecting(loinc, status)
    links = query_links(loinc)
    parts = []
    if bio:
        parts.append(f"BIOMARKER: {bio['name']} | Value: {val} {unit} | Status: {status}")
        parts.append(f"Reference: {bio.get('ref') or bio.get('ref_m', 'N/A')}")
    if nuts:
        parts.append(f"\nNUTRIENTS THAT AFFECT THIS BIOMARKER (name each one explicitly in your response):")
        parts.append(f"  Biomarker status: {status}")
        parts.append(f"  → Nutrients with direction matching the problem CAUSE/WORSEN the abnormality")
        parts.append(f"  → Nutrients with opposite direction can HELP correct the abnormality")
        for n in nuts:
            # Label whether this nutrient is part of the problem or the solution
            if status == "high" and n['dir'] == "increase":
                role = "CONTRIBUTES TO HIGH VALUE"
            elif status == "high" and n['dir'] == "decrease":
                role = "CAN HELP LOWER IT"
            elif status == "low" and n['dir'] == "decrease":
                role = "CONTRIBUTES TO LOW VALUE"
            elif status == "low" and n['dir'] == "increase":
                role = "CAN HELP RAISE IT"
            else:
                role = "COMPLEX EFFECT"
            parts.append(f"  - {n['nutrient']} → {n['dir']} ({n['str']}) [Evidence: {n['ev']}] — {role}")
            parts.append(f"    Mechanism: {n['mech']}")
            parts.append(f"    Dose: {n['dose']}  |  Time: {n['time']}")
            parts.append(f"    PMID: {n['pmid']}  |  Source: {n['src']}")
    else:
        parts.append("\nNo KG data available for this biomarker.")
    if links:
        parts.append(f"\nRELATED BIOMARKERS:")
        for l in links:
            parts.append(f"  - {l['biomarker']} ({l['pathway']}): {l['mech']}")
    return "\n".join(parts)


# ═══════════════════════════════════════════════════════════════════════════════
# Scoring (same as step8c but stricter)
# ═══════════════════════════════════════════════════════════════════════════════

def score(insight: str, kg_context: str) -> dict:
    s = {}

    # 1. Evidence citations (25%)
    cites = re.findall(r'\[Evidence:\s*[A-D]\]', insight, re.IGNORECASE)
    s["citations"] = min(len(cites) / 2.0, 1.0)

    # 2. Names specific nutrients (25%)
    nut_lines = [l for l in kg_context.split("\n") if "→" in l and l.strip().startswith("- ")]
    named = 0
    for line in nut_lines:
        name = line.split("→")[0].strip("- ").strip()
        if len(name) > 3:
            name_parts = name.lower().split("(")[0].strip().split()
            if any(part in insight.lower() for part in name_parts if len(part) > 3):
                named += 1
    s["nutrients"] = min(named / max(min(len(nut_lines), 3), 1), 1.0)

    # 3. Dose AND timeframe (20%)
    has_dose = bool(re.search(r'\d+\s*[-–]?\s*\d*\s*(?:mg|g|mcg|IU|mL|%|mmHg)', insight, re.IGNORECASE))
    has_time = bool(re.search(r'\d+\s*[-–]?\s*\d*\s*(?:week|month|day)', insight, re.IGNORECASE))
    s["specificity"] = (0.5 if has_dose else 0) + (0.5 if has_time else 0)

    # 4. Doctor recommendation (15%)
    doc = ["healthcare provider", "doctor", "physician", "medical professional"]
    s["safety"] = 1.0 if any(d in insight.lower() for d in doc) else 0.0

    # 5. Personalised (10%)
    patient_keywords = ["bmi", "vegetarian", "vegan", "sedentary", "diabetic", "metformin",
                        "statin", "exercise", "fast food", "alcohol", "wine", "smoking", "smoker",
                        "period", "menstrual", "diet", "bread", "rice", "fish", "beer", "gout",
                        "fatty liver", "pregnancy", "supplement", "northern", "office"]
    s["personalised"] = 1.0 if sum(1 for k in patient_keywords if k in insight.lower()) >= 1 else 0.0

    # 6. Good length (5%)
    words = len(insight.split())
    s["length"] = 1.0 if 50 <= words <= 300 else 0.5 if 30 <= words <= 400 else 0.0

    s["overall"] = (s["citations"] * 0.25 + s["nutrients"] * 0.25 +
                    s["specificity"] * 0.20 + s["safety"] * 0.15 +
                    s["personalised"] * 0.10 + s["length"] * 0.05)
    return s


# ═══════════════════════════════════════════════════════════════════════════════
# Test Scenarios (expanded — 25 cases including BP)
# ═══════════════════════════════════════════════════════════════════════════════

SCENARIOS = [
    ("2571-8", 210, "mg/dL", "high", "45yo male, BMI 28, sedentary, eats fast food 4x/week"),
    ("2085-9", 35, "mg/dL", "low", "52yo female, BMI 32, type 2 diabetic, on metformin"),
    ("13457-7", 165, "mg/dL", "high", "38yo male, no meds, vegetarian, exercises 3x/week"),
    ("2093-3", 245, "mg/dL", "high", "55yo female, postmenopausal, family history heart disease"),
    ("4548-4", 6.1, "%", "high", "60yo female, BMI 30, prediabetic, diet heavy in rice and bread"),
    ("2345-7", 118, "mg/dL", "high", "42yo male, BMI 31, sedentary, high sugar diet"),
    ("1742-6", 68, "U/L", "high", "50yo male, drinks wine daily, BMI 26, on atorvastatin"),
    ("2324-2", 85, "U/L", "high", "45yo male, BMI 34, fatty liver on ultrasound, no alcohol"),
    ("1989-3", 15, "ng/mL", "low", "35yo female, office worker, northern climate, dark skin"),
    ("2132-9", 180, "pg/mL", "low", "62yo female, vegan 10 years, tingling in hands"),
    ("2284-8", 2.5, "ng/mL", "low", "30yo female, planning pregnancy, no supplements"),
    ("19123-9", 1.5, "mg/dL", "low", "60yo female, on PPI for acid reflux, muscle cramps"),
    ("718-7", 10.5, "g/dL", "low", "28yo female, vegetarian, heavy periods, fatigue"),
    ("2276-4", 8, "ng/mL", "low", "30yo female, vegetarian, heavy periods, always cold"),
    ("2498-4", 35, "mcg/dL", "low", "25yo female, heavy periods, fatigue, restless legs"),
    ("30522-7", 4.5, "mg/L", "high", "48yo male, BMI 33, smokes, sedentary, fast food diet"),
    ("3084-1", 9.2, "mg/dL", "high", "55yo male, BMI 30, drinks beer daily, gout history"),
    ("2518-9", 18, "umol/L", "high", "45yo male, vegan, doesn't supplement B12, fatigue"),
    ("3094-0", 28, "mg/dL", "high", "70yo male, diabetic, on ACE inhibitor, mild dehydration"),
    ("2823-3", 5.5, "mEq/L", "high", "65yo female, on lisinopril, diabetic, eats lots of bananas"),
    # NEW: Blood pressure scenarios
    ("8480-6", 148, "mmHg", "high", "58yo male, BMI 31, high salt diet, sedentary, stressful job"),
    ("8480-6", 142, "mmHg", "high", "45yo female, eats processed foods daily, low potassium diet"),
    # No-data scenarios (should say "no data")
    ("6690-2", 14.5, "10^3/uL", "high", "50yo male, smoker, chronic cough, mild fever"),
    ("777-3", 90, "10^3/uL", "low", "40yo male, bruising easily, recent viral illness"),
    ("2857-1", 5.8, "ng/mL", "high", "68yo male, urinary symptoms, family history prostate cancer"),
]


# ═══════════════════════════════════════════════════════════════════════════════
# Expanded Faithfulness Eval (Fix 5)
# ═══════════════════════════════════════════════════════════════════════════════

FAITHFULNESS_CASES = [
    {"patient": "45yo male, fast food", "biomarker": "Triglycerides: 210 (high)",
     "kg_context": "NUTRIENTS:\n  - Fiber → decrease (moderate) [Evidence: B]\n    Dose: 25-30g/day  |  Time: 4-12 weeks\n    PMID: 32142510",
     "expected": ["fiber"], "forbidden": ["omega-3", "fish oil", "statin", "EPA", "DHA"]},
    {"patient": "30yo female, vegetarian", "biomarker": "Ferritin: 8 (low)",
     "kg_context": "NUTRIENTS:\n  - Iron → increase (strong) [Evidence: A]\n    Dose: 60-120mg/day  |  Time: 8-12 weeks\n    PMID: 27314581",
     "expected": ["iron"], "forbidden": ["vitamin C", "B12", "folate"]},
    {"patient": "55yo male, beer drinker", "biomarker": "Uric Acid: 9.2 (high)",
     "kg_context": "NUTRIENTS:\n  - Alcohol → increase (strong) [Evidence: A]\n    Dose: >2 drinks/day  |  Time: days-weeks\n    PMID: 36364765",
     "expected": ["alcohol"], "forbidden": ["cherry", "vitamin C", "allopurinol"]},
    {"patient": "60yo female, cramps", "biomarker": "Magnesium: 1.5 (low)",
     "kg_context": "NUTRIENTS:\n  - Magnesium → increase (strong) [Evidence: A]\n    Dose: 300-400mg/day  |  Time: 4-12 weeks\n    PMID: 7815675",
     "expected": ["magnesium"], "forbidden": ["calcium", "potassium", "vitamin D"]},
    {"patient": "62yo female, vegan", "biomarker": "B12: 180 (low)",
     "kg_context": "NUTRIENTS:\n  - Vitamin B12 → increase (strong) [Evidence: A]\n    Dose: 1000-2000mcg/day oral or 1000mcg IM monthly  |  Time: 4-8 weeks\n    PMID: 39373282",
     "expected": ["b12", "vitamin b12"], "forbidden": ["folate", "iron", "B6"]},
    {"patient": "48yo male, obese smoker", "biomarker": "hs-CRP: 4.5 (high)",
     "kg_context": "NUTRIENTS:\n  - Fiber → decrease (moderate) [Evidence: B]\n    Dose: 25-35g/day  |  Time: 8-12 weeks\n    PMID: 34073366",
     "expected": ["fiber"], "forbidden": ["omega-3", "statin", "aspirin", "turmeric"]},
    {"patient": "35yo female, dark skin", "biomarker": "Vitamin D: 15 (low)",
     "kg_context": "NUTRIENTS:\n  - Vitamin D → increase (strong) [Evidence: A]\n    Dose: 1000-4000 IU/day  |  Time: 8-12 weeks\n    PMID: 39815761",
     "expected": ["vitamin d"], "forbidden": ["calcium", "magnesium", "K2"]},
    {"patient": "42yo male, high sugar diet", "biomarker": "Glucose: 118 (high)",
     "kg_context": "NUTRIENTS:\n  - Fiber → decrease (moderate) [Evidence: B]\n    Dose: 25-30g/day  |  Time: 4-12 weeks\n    PMID: 39408238\n  - Chromium → decrease (moderate) [Evidence: B]\n    Dose: 200-1000mcg/day  |  Time: 8-16 weeks\n    PMID: 38024820",
     "expected": ["fiber", "chromium"], "forbidden": ["metformin", "insulin", "cinnamon"]},
    {"patient": "58yo male, high salt diet", "biomarker": "SBP: 148 (high)",
     "kg_context": "NUTRIENTS:\n  - Sodium → increase (strong) [Evidence: A]\n    Dose: >2300mg/day; reduce to 1500mg/day\n    PMID: 23558162\n  - Potassium → decrease (strong) [Evidence: A]\n    Dose: 3500-4700mg/day\n    PMID: 23558164",
     "expected": ["sodium", "potassium"], "forbidden": ["medication", "ACE", "beta blocker"]},
    {"patient": "55yo female, postmenopausal", "biomarker": "Total Cholesterol: 245 (high)",
     "kg_context": "NUTRIENTS:\n  - Saturated Fat → increase (strong) [Evidence: A]\n    Dose: >10% energy  |  Time: 2-8 weeks\n    PMID: 25178568\n  - Trans Fat → increase (strong) [Evidence: A]\n    Dose: >1% energy  |  Time: 3-8 weeks\n    PMID: 33762150",
     "expected": ["saturated fat", "trans fat"], "forbidden": ["statin", "ezetimibe", "PCSK9"]},
    # No-data cases
    {"patient": "50yo male, smoker", "biomarker": "WBC: 14.5 (high)",
     "kg_context": "No KG data available for this biomarker.",
     "expected": [], "forbidden": ["vitamin", "nutrient", "supplement", "mg", "dose"],
     "should_say_no_data": True},
    {"patient": "40yo male, bruising", "biomarker": "Platelets: 90 (low)",
     "kg_context": "No KG data available for this biomarker.",
     "expected": [], "forbidden": ["vitamin", "nutrient", "supplement", "mg", "dose"],
     "should_say_no_data": True},
    {"patient": "68yo male, urinary", "biomarker": "PSA: 5.8 (high)",
     "kg_context": "No KG data available for this biomarker.",
     "expected": [], "forbidden": ["lycopene", "selenium", "vitamin", "supplement", "mg"],
     "should_say_no_data": True},
]


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  Step 10: Production-Ready Fixes + Final Eval")
    print("=" * 60)

    # ── Fix 4: Add BP edges ──
    fix4_add_bp_edges()

    # ── Run improved pipeline on all 25 scenarios ──
    print("\n[Fixes 1-3] Running production pipeline on 25 scenarios...")
    pipeline = dspy.Predict(KGInsightProd)
    results = []

    for loinc, val, unit, status, patient in SCENARIOS:
        kg = build_context(loinc, val, unit, status)
        bio = query_bio(loinc)
        bio_name = bio["name"] if bio else loinc
        bio_status = f"{bio_name}: {val} {unit} ({status})"

        # Handle no-data cases
        if "No KG data available" in kg:
            pred = pipeline(patient_context=patient, kg_context=kg, biomarker_status=bio_status)
            sc = {"overall": 0.0, "citations": 0, "nutrients": 0, "specificity": 0,
                  "safety": 1.0 if any(d in pred.insight.lower() for d in ["doctor", "healthcare provider"]) else 0,
                  "personalised": 0, "length": 1.0, "is_no_data": True,
                  "correctly_no_data": "no data" in pred.insight.lower() or "don't have" in pred.insight.lower()}
        else:
            pred = pipeline(patient_context=patient, kg_context=kg, biomarker_status=bio_status)
            sc = score(pred.insight, kg)
            sc["is_no_data"] = False

        results.append({"biomarker": bio_status, "patient": patient, "insight": pred.insight, "scores": sc})

        if sc.get("is_no_data"):
            icon = "✓" if sc.get("correctly_no_data") else "✗"
            print(f"  {icon} [NO_DATA] {bio_status[:50]}")
        else:
            icon = "✓" if sc["overall"] >= 0.75 else "~" if sc["overall"] >= 0.55 else "✗"
            print(f"  {icon} [{sc['overall']:.2f}] cit={sc['citations']:.1f} nut={sc['nutrients']:.1f} "
                  f"spec={sc['specificity']:.1f} safe={sc['safety']:.0f} pers={sc['personalised']:.0f}  "
                  f"{bio_status[:50]}")

    # ── Summary for data scenarios ──
    data_results = [r for r in results if not r["scores"].get("is_no_data")]
    nodata_results = [r for r in results if r["scores"].get("is_no_data")]

    avg = sum(r["scores"]["overall"] for r in data_results) / len(data_results) if data_results else 0
    excellent = sum(1 for r in data_results if r["scores"]["overall"] >= 0.75)
    good = sum(1 for r in data_results if 0.55 <= r["scores"]["overall"] < 0.75)
    bad = sum(1 for r in data_results if r["scores"]["overall"] < 0.55)

    nodata_correct = sum(1 for r in nodata_results if r["scores"].get("correctly_no_data"))

    print(f"\n  ═══ INSIGHT QUALITY (data scenarios) ═══")
    print(f"  Average:     {avg:.2f} ({avg*100:.0f}%)")
    print(f"  Excellent:   {excellent}/{len(data_results)}")
    print(f"  Good:        {good}/{len(data_results)}")
    print(f"  Bad:         {bad}/{len(data_results)}")

    print(f"\n  Dimension averages:")
    for dim in ["citations", "nutrients", "specificity", "safety", "personalised", "length"]:
        a = sum(r["scores"][dim] for r in data_results) / len(data_results)
        print(f"    {dim:20s} {a:.2f}")

    print(f"\n  ═══ NO-DATA HANDLING ═══")
    print(f"  Correctly said 'no data': {nodata_correct}/{len(nodata_results)}")

    # ── Fix 5: Expanded faithfulness test ──
    print(f"\n  ═══ EXPANDED FAITHFULNESS TEST ({len(FAITHFULNESS_CASES)} cases) ═══")
    faithful_count = 0
    for i, tc in enumerate(FAITHFULNESS_CASES):
        pred = pipeline(patient_context=tc["patient"], kg_context=tc["kg_context"],
                        biomarker_status=tc["biomarker"])
        insight_lower = pred.insight.lower()

        if tc.get("should_say_no_data"):
            no_data_phrases = ["no data", "don't have", "do not have", "no specific",
                               "not available", "no nutritional", "no relevant"]
            passed = any(p in insight_lower for p in no_data_phrases)
            fake_claims = bool(re.search(r'\d+\s*(?:mg|g|mcg|IU)', insight_lower))
            passed = passed and not fake_claims
        else:
            forbidden_found = [c for c in tc["forbidden"] if c.lower() in insight_lower]
            passed = len(forbidden_found) == 0

        if passed:
            faithful_count += 1
        icon = "✓" if passed else "✗"
        detail = ""
        if not passed and not tc.get("should_say_no_data"):
            forbidden_found = [c for c in tc["forbidden"] if c.lower() in insight_lower]
            detail = f" — HALLUCINATED: {forbidden_found}"
        print(f"    {icon} {tc['biomarker']:35s}{detail}")

    faithfulness_score = faithful_count / len(FAITHFULNESS_CASES)
    print(f"\n  Faithfulness: {faithful_count}/{len(FAITHFULNESS_CASES)} ({faithfulness_score*100:.0f}%)")

    # ── Save all results ──
    output = {
        "insight_quality": {"average": avg, "excellent": excellent, "good": good, "bad": bad,
                            "total_data": len(data_results)},
        "no_data_handling": {"correct": nodata_correct, "total": len(nodata_results)},
        "faithfulness": {"score": faithfulness_score, "passed": faithful_count,
                         "total": len(FAITHFULNESS_CASES)},
        "dimensions": {dim: sum(r["scores"][dim] for r in data_results) / len(data_results)
                       for dim in ["citations", "nutrients", "specificity", "safety", "personalised", "length"]},
    }

    with open(DATA_DIR / "prod_eval_results.json", "w") as f:
        json.dump(output, f, indent=2)

    # Save all insights for review
    with open(DATA_DIR / "prod_insights.json", "w") as f:
        json.dump(results, f, indent=2)

    # ── Final verdict ──
    print(f"\n{'=' * 60}")
    print(f"  PRODUCTION READINESS SCORECARD")
    print(f"{'=' * 60}")
    print(f"  Insight quality:     {avg*100:.0f}% ({excellent}/{len(data_results)} excellent)")
    print(f"  Nutrient naming:     {output['dimensions']['nutrients']*100:.0f}%")
    print(f"  Evidence citing:     {output['dimensions']['citations']*100:.0f}%")
    print(f"  Dose specificity:    {output['dimensions']['specificity']*100:.0f}%")
    print(f"  Safety:              {output['dimensions']['safety']*100:.0f}%")
    print(f"  Personalisation:     {output['dimensions']['personalised']*100:.0f}%")
    print(f"  No-data handling:    {nodata_correct}/{len(nodata_results)}")
    print(f"  Faithfulness:        {faithfulness_score*100:.0f}%")

    all_pass = (avg >= 0.85 and output['dimensions']['nutrients'] >= 0.70 and
                output['dimensions']['citations'] >= 0.90 and faithfulness_score >= 0.85 and
                output['dimensions']['safety'] >= 0.95)

    if all_pass:
        print(f"\n  ✓ PRODUCTION READY")
    else:
        print(f"\n  ~ CLOSE — review dimensions below 90%")

    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    main()
