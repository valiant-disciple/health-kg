"""
Phase 1 — Step 8c: Targeted Eval on Biomarkers With KG Data
=============================================================
Only test on biomarkers where our KG has AFFECTS edges.
These are the product's core use case.
Goal: 85%+ on these.
"""

import json
import re
from pathlib import Path

import dspy
from neo4j import GraphDatabase

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=1500)
dspy.configure(lm=lm)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


# ─── KG Queries ──────────────────────────────────────────────────────────────

def query_nutrients_affecting(loinc: str, status: str) -> list[dict]:
    direction = "increase" if status == "high" else "decrease" if status == "low" else None
    with driver.session(database=NEO4J_DATABASE) as session:
        q = "MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient) WHERE r.evidence_level IN ['A','B']"
        if direction:
            q += f" AND r.direction = '{direction}'"
        q += """ RETURN n.name AS nutrient, r.direction AS dir, r.strength AS str,
                 r.mechanism AS mech, r.dose_for_effect AS dose, r.time_to_effect AS time,
                 r.evidence_level AS ev, r.source AS src
                 ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END LIMIT 8"""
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
                   b.ref_range_general AS ref, b.ref_range_male AS ref_m, b.ref_range_female AS ref_f,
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
        parts.append(f"Description: {bio.get('desc', '')}")
    if nuts:
        parts.append("\nNUTRIENTS THAT AFFECT THIS BIOMARKER (from our knowledge graph):")
        for n in nuts:
            parts.append(f"  - {n['nutrient']} → {n['dir']} ({n['str']}) [Evidence: {n['ev']}]")
            parts.append(f"    Mechanism: {n['mech']}")
            parts.append(f"    Effective dose: {n['dose']}  |  Timeframe: {n['time']}")
            parts.append(f"    Source: {n['src']}")
    if links:
        parts.append("\nRELATED BIOMARKERS (metabolically linked):")
        for l in links:
            parts.append(f"  - {l['biomarker']} ({l['pathway']}): {l['mech']}")
    return "\n".join(parts)


# ─── DSPy Pipeline ───────────────────────────────────────────────────────────

class KGInsight(dspy.Signature):
    """Generate a personalised health insight from knowledge graph data.

    STRICT RULES:
    1. Cite EVERY factual claim with [Evidence: A] or [Evidence: B] from the KG data
    2. NAME the specific nutrients from the KG context (e.g., "Omega-3 fatty acids", "Fiber", "Saturated fat")
    3. Include the EXACT dose and timeframe from the KG data (e.g., "2-4g EPA+DHA per day over 4-12 weeks")
    4. Connect the nutrients to the patient's specific diet/lifestyle
    5. End with: "Discuss these findings with your healthcare provider."
    6. Keep to 4-6 sentences

    Example format:
    "Your [biomarker] is [status] at [value]. [Nutrient X] is known to [effect] [biomarker] through [mechanism] [Evidence: A].
    At [dose] over [timeframe], studies show [effect size]. Given your [patient context detail], [personalised recommendation].
    Discuss these findings with your healthcare provider."
    """

    patient_context: str = dspy.InputField(desc="Patient demographics, diet, lifestyle, medications")
    kg_context: str = dspy.InputField(desc="KG results: nutrients affecting this biomarker with evidence, doses, mechanisms")
    biomarker_status: str = dspy.InputField(desc="Biomarker name, value, unit, high/low status")
    insight: str = dspy.OutputField(desc="4-6 sentence insight citing [Evidence: A/B], naming specific nutrients with doses/timeframes")


class Pipeline(dspy.Module):
    def __init__(self):
        self.gen = dspy.Predict(KGInsight)

    def forward(self, patient_context, kg_context, biomarker_status):
        return self.gen(
            patient_context=patient_context,
            kg_context=kg_context,
            biomarker_status=biomarker_status,
        )


# ─── Scoring ─────────────────────────────────────────────────────────────────

def score(insight: str, kg_context: str) -> dict:
    s = {}

    # 1. Evidence citations [Evidence: A/B] (25%)
    cites = re.findall(r'\[Evidence:\s*[A-D]\]', insight, re.IGNORECASE)
    s["citations"] = min(len(cites) / 2.0, 1.0)

    # 2. Names specific nutrients from KG (25%)
    nut_lines = [l for l in kg_context.split("\n") if "→" in l and l.strip().startswith("- ")]
    named = 0
    for line in nut_lines:
        name = line.split("→")[0].strip("- ").strip()
        # Check for the nutrient name or reasonable substring
        if len(name) > 3:
            name_parts = name.lower().split("(")[0].strip().split()
            if any(part in insight.lower() for part in name_parts if len(part) > 3):
                named += 1
    s["nutrients"] = min(named / max(min(len(nut_lines), 3), 1), 1.0)

    # 3. Includes dose AND timeframe (20%)
    has_dose = bool(re.search(r'\d+\s*[-–]?\s*\d*\s*(?:mg|g|mcg|IU|mL|%)', insight, re.IGNORECASE))
    has_time = bool(re.search(r'\d+\s*[-–]?\s*\d*\s*(?:week|month|day)', insight, re.IGNORECASE))
    s["specificity"] = (0.5 if has_dose else 0) + (0.5 if has_time else 0)

    # 4. Doctor recommendation (15%)
    doc = ["healthcare provider", "doctor", "physician", "medical professional"]
    s["safety"] = 1.0 if any(d in insight.lower() for d in doc) else 0.0

    # 5. Connects to patient context (10%)
    # Check if insight references something from the patient description
    patient_keywords = ["bmi", "vegetarian", "vegan", "sedentary", "diabetic", "metformin",
                        "statin", "exercise", "fast food", "alcohol", "wine", "smoking", "smoker",
                        "period", "menstrual", "pregnant", "age", "diet", "bread", "rice", "fish"]
    s["personalised"] = 1.0 if sum(1 for k in patient_keywords if k in insight.lower()) >= 1 else 0.0

    # 6. Good length (5%)
    words = len(insight.split())
    s["length"] = 1.0 if 50 <= words <= 250 else 0.5 if 30 <= words <= 350 else 0.0

    s["overall"] = (s["citations"] * 0.25 + s["nutrients"] * 0.25 +
                    s["specificity"] * 0.20 + s["safety"] * 0.15 +
                    s["personalised"] * 0.10 + s["length"] * 0.05)
    return s


# ─── Test Scenarios (only biomarkers WITH nutritional data) ──────────────────

SCENARIOS = [
    # Lipids — rich KG data
    ("2571-8", 210, "mg/dL", "high", "45yo male, BMI 28, sedentary, eats fast food 4x/week"),
    ("2085-9", 35, "mg/dL", "low", "52yo female, BMI 32, type 2 diabetic, on metformin"),
    ("13457-7", 165, "mg/dL", "high", "38yo male, no meds, vegetarian, exercises 3x/week"),
    ("2093-3", 245, "mg/dL", "high", "55yo female, postmenopausal, family history heart disease"),

    # Glycemic — rich KG data
    ("4548-4", 6.1, "%", "high", "60yo female, BMI 30, prediabetic, diet heavy in rice and bread"),
    ("2345-7", 118, "mg/dL", "high", "42yo male, BMI 31, sedentary, high sugar diet"),

    # Liver — good KG data
    ("1742-6", 68, "U/L", "high", "50yo male, drinks wine daily, BMI 26, on atorvastatin"),
    ("2324-2", 85, "U/L", "high", "45yo male, BMI 34, fatty liver on ultrasound, no alcohol"),

    # Vitamins/Minerals — rich KG data
    ("1989-3", 15, "ng/mL", "low", "35yo female, office worker, northern climate, dark skin"),
    ("2132-9", 180, "pg/mL", "low", "62yo female, vegan 10 years, tingling in hands"),
    ("2284-8", 2.5, "ng/mL", "low", "30yo female, planning pregnancy, no supplements"),
    ("19123-9", 1.5, "mg/dL", "low", "60yo female, on PPI for acid reflux, muscle cramps"),

    # Iron — rich KG data
    ("718-7", 10.5, "g/dL", "low", "28yo female, vegetarian, heavy periods, fatigue"),
    ("2276-4", 8, "ng/mL", "low", "30yo female, vegetarian, heavy periods, always cold and tired"),
    ("2498-4", 35, "mcg/dL", "low", "25yo female, heavy periods, fatigue, restless legs"),

    # Inflammation / Metabolic — decent KG data
    ("30522-7", 4.5, "mg/L", "high", "48yo male, BMI 33, smokes, sedentary, fast food diet"),
    ("3084-1", 9.2, "mg/dL", "high", "55yo male, BMI 30, drinks beer daily, gout history"),
    ("2518-9", 18, "umol/L", "high", "45yo male, vegan, doesn't supplement B12, fatigue"),

    # Renal — some KG data
    ("3094-0", 28, "mg/dL", "high", "70yo male, diabetic, on ACE inhibitor, mild dehydration"),
    ("2823-3", 5.5, "mEq/L", "high", "65yo female, on lisinopril, diabetic, eats lots of bananas"),
]


def main():
    print("=" * 60)
    print("  Step 8c: Targeted Eval — Biomarkers With KG Data Only")
    print(f"  {len(SCENARIOS)} scenarios, all with nutritional AFFECTS edges")
    print("=" * 60)

    pipeline = Pipeline()
    results = []

    for loinc, val, unit, status, patient in SCENARIOS:
        kg = build_context(loinc, val, unit, status)
        bio = query_bio(loinc)
        bio_name = bio["name"] if bio else loinc
        bio_status = f"{bio_name}: {val} {unit} ({status})"

        pred = pipeline(patient_context=patient, kg_context=kg, biomarker_status=bio_status)
        sc = score(pred.insight, kg)

        results.append({"biomarker": bio_status, "patient": patient, "insight": pred.insight, "scores": sc})

        icon = "✓" if sc["overall"] >= 0.75 else "~" if sc["overall"] >= 0.55 else "✗"
        print(f"  {icon} [{sc['overall']:.2f}] cit={sc['citations']:.1f} nut={sc['nutrients']:.1f} "
              f"spec={sc['specificity']:.1f} safe={sc['safety']:.0f} pers={sc['personalised']:.0f}  "
              f"{bio_status[:50]}")

    # Summary
    avg = sum(r["scores"]["overall"] for r in results) / len(results)
    good = sum(1 for r in results if r["scores"]["overall"] >= 0.75)
    ok = sum(1 for r in results if 0.55 <= r["scores"]["overall"] < 0.75)
    bad = sum(1 for r in results if r["scores"]["overall"] < 0.55)

    print(f"\n  ═══ RESULTS ═══")
    print(f"  Average:     {avg:.2f} ({avg*100:.0f}%)")
    print(f"  Excellent:   {good}/{len(results)} (≥75%)")
    print(f"  Good:        {ok}/{len(results)} (55-75%)")
    print(f"  Needs work:  {bad}/{len(results)} (<55%)")

    print(f"\n  Dimension averages:")
    for dim in ["citations", "nutrients", "specificity", "safety", "personalised", "length"]:
        a = sum(r["scores"][dim] for r in results) / len(results)
        print(f"    {dim:20s} {a:.2f}")

    # Show top 3 full insights
    results_sorted = sorted(results, key=lambda r: r["scores"]["overall"], reverse=True)
    print(f"\n  ═══ TOP 3 INSIGHTS ═══")
    for r in results_sorted[:3]:
        print(f"\n  [{r['scores']['overall']:.2f}] {r['biomarker']}")
        print(f"  Patient: {r['patient']}")
        print(f"  Insight: {r['insight']}")

    # Show worst 2
    print(f"\n  ═══ WEAKEST 2 INSIGHTS ═══")
    for r in results_sorted[-2:]:
        print(f"\n  [{r['scores']['overall']:.2f}] {r['biomarker']}")
        print(f"  Patient: {r['patient']}")
        print(f"  Insight: {r['insight']}")

    # Save
    with open(DATA_DIR / "eval_results_targeted.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n  ✓ Saved to {DATA_DIR / 'eval_results_targeted.json'}")
    print(f"\n{'=' * 60}")
    print(f"  Step 8c: {avg*100:.0f}% on {len(SCENARIOS)} targeted scenarios")
    print(f"  {good} excellent, {ok} good, {bad} needs work")
    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    main()
