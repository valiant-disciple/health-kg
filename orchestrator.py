"""
Health KG Orchestrator
======================
The production brain. Takes a FULL blood panel + patient context,
not one biomarker at a time.

1. Ingests a complete blood panel (20-40 values)
2. Flags abnormal values using reference ranges from KG
3. Detects CRITICAL values (emergency vs routine)
4. Prioritizes which biomarkers to address (not all of them)
5. Groups related biomarkers (lipid panel together, liver panel together)
6. Traverses KG for each group
7. Synthesizes across groups (common dietary threads)
8. Generates ONE coherent report, not 20 separate insights
"""

import json
import re
import sys
from pathlib import Path
from dataclasses import dataclass, field

import dspy
from neo4j import GraphDatabase

sys.stdout.reconfigure(line_buffering=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=3000)
dspy.configure(lm=lm)


# ─── Data structures ────────────────────────────────────────────────────────

@dataclass
class LabResult:
    name: str
    loinc: str
    value: float
    unit: str
    status: str = "normal"  # normal, low, high, critical_low, critical_high
    ref_range: str = ""
    category: str = ""

@dataclass
class BiomarkerGroup:
    name: str  # "Lipid Panel", "Liver Function", etc.
    results: list[LabResult] = field(default_factory=list)
    kg_context: str = ""
    has_abnormal: bool = False

@dataclass
class PatientPanel:
    patient_context: str
    results: list[LabResult] = field(default_factory=list)
    groups: list[BiomarkerGroup] = field(default_factory=list)
    critical_alerts: list[LabResult] = field(default_factory=list)


# ─── Step 1: Map raw lab values to Biomarker nodes ──────────────────────────

def map_lab_to_biomarker(name: str, value: float) -> LabResult | None:
    """Look up a lab test in our KG by name, get LOINC code + reference ranges."""
    with driver.session(database=NEO4J_DATABASE) as session:
        # Try full-text search first
        result = session.run("""
            CALL db.index.fulltext.queryNodes('biomarker_search', $query)
            YIELD node, score
            WHERE score > 0.5
            RETURN node.loinc_code AS loinc, node.name AS name, node.full_name AS full_name,
                   node.unit AS unit, node.ref_range_general AS ref,
                   node.critical_low AS crit_low, node.critical_high AS crit_high,
                   node.category AS category
            LIMIT 1
        """, {"query": name})
        record = result.single()

        if not record:
            # Fallback: exact name match
            result = session.run("""
                MATCH (b:Biomarker)
                WHERE toLower(b.name) = toLower($name) OR toLower(b.full_name) = toLower($name)
                RETURN b.loinc_code AS loinc, b.name AS name, b.full_name AS full_name,
                       b.unit AS unit, b.ref_range_general AS ref,
                       b.critical_low AS crit_low, b.critical_high AS crit_high,
                       b.category AS category
                LIMIT 1
            """, {"name": name})
            record = result.single()

        if not record:
            return None

        # Determine status from reference range
        status = "normal"
        crit_low = record["crit_low"]
        crit_high = record["crit_high"]

        if crit_low is not None and value <= crit_low:
            status = "critical_low"
        elif crit_high is not None and value >= crit_high:
            status = "critical_high"
        else:
            # Parse ref range for high/low (basic heuristic)
            ref = record["ref"] or ""
            # Try to extract numbers from ref range
            numbers = re.findall(r'[\d.]+', ref)
            if len(numbers) >= 2:
                lo, hi = float(numbers[0]), float(numbers[-1])
                if value < lo:
                    status = "low"
                elif value > hi:
                    status = "high"
            elif "< " in ref.lower() or "<" in ref:
                nums = re.findall(r'[\d.]+', ref)
                if nums and value > float(nums[0]):
                    status = "high"
            elif "> " in ref.lower() or "≥" in ref or ">=" in ref:
                nums = re.findall(r'[\d.]+', ref)
                if nums and value < float(nums[0]):
                    status = "low"

        return LabResult(
            name=record["name"] or record["full_name"],
            loinc=record["loinc"],
            value=value,
            unit=record["unit"] or "",
            status=status,
            ref_range=record["ref"] or "",
            category=record["category"] or "unknown",
        )


# ─── Step 2: Group related biomarkers ───────────────────────────────────────

PANEL_GROUPS = {
    "Lipid Panel": ["lipid"],
    "Liver Function": ["hepatic"],
    "Kidney Function": ["renal"],
    "Blood Sugar / Diabetes": ["metabolic"],
    "Blood Count": ["cbc", "hematology"],
    "Thyroid": ["thyroid"],
    "Vitamins & Minerals": ["vitamin", "mineral"],
    "Inflammation": ["inflammation"],
    "Cardiac": ["cardiac"],
    "Cardiovascular": ["cardiovascular"],
    "Hormones": ["hormone"],
    "Coagulation": ["coagulation"],
}

def group_results(results: list[LabResult]) -> list[BiomarkerGroup]:
    """Group lab results by clinical panel."""
    groups = {}
    ungrouped = []

    for r in results:
        placed = False
        for group_name, categories in PANEL_GROUPS.items():
            if r.category in categories:
                if group_name not in groups:
                    groups[group_name] = BiomarkerGroup(name=group_name)
                groups[group_name].results.append(r)
                if r.status != "normal":
                    groups[group_name].has_abnormal = True
                placed = True
                break
        if not placed:
            ungrouped.append(r)

    # Add ungrouped as "Other"
    if ungrouped:
        other = BiomarkerGroup(name="Other Tests")
        other.results = ungrouped
        other.has_abnormal = any(r.status != "normal" for r in ungrouped)
        groups["Other Tests"] = other

    # Sort: groups with abnormal values first
    sorted_groups = sorted(groups.values(), key=lambda g: (not g.has_abnormal, g.name))
    return sorted_groups


# ─── Step 3: KG traversal per group ─────────────────────────────────────────

def get_kg_context_for_group(group: BiomarkerGroup) -> str:
    """Traverse KG for all abnormal biomarkers in a group."""
    parts = []
    parts.append(f"=== {group.name} ===")

    for r in group.results:
        status_label = {
            "normal": "✓ Normal", "low": "↓ LOW", "high": "↑ HIGH",
            "critical_low": "⚠ CRITICALLY LOW", "critical_high": "⚠ CRITICALLY HIGH",
        }.get(r.status, r.status)
        parts.append(f"\n{r.name}: {r.value} {r.unit} — {status_label} (ref: {r.ref_range})")

        if r.status == "normal":
            continue

        # Get nutrients affecting this biomarker
        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run("""
                MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
                WHERE r.evidence_level IN ['A','B']
                RETURN n.name AS nutrient, r.direction AS dir, r.strength AS str,
                       r.mechanism AS mech, r.dose_for_effect AS dose,
                       r.time_to_effect AS time, r.evidence_level AS ev
                ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
                LIMIT 6
            """, {"loinc": r.loinc})
            nutrients = [dict(rec) for rec in result]

        if nutrients:
            for n in nutrients:
                if r.status in ("high", "critical_high") and n["dir"] == "increase":
                    role = "CONTRIBUTING TO HIGH"
                elif r.status in ("high", "critical_high") and n["dir"] == "decrease":
                    role = "CAN HELP LOWER"
                elif r.status in ("low", "critical_low") and n["dir"] == "decrease":
                    role = "CONTRIBUTING TO LOW"
                elif r.status in ("low", "critical_low") and n["dir"] == "increase":
                    role = "CAN HELP RAISE"
                else:
                    role = "COMPLEX EFFECT"
                parts.append(f"  - {n['nutrient']} → {n['dir']} ({n['str']}) [Evidence: {n['ev']}] — {role}")
                parts.append(f"    Dose: {n['dose']}  |  Time: {n['time']}")

        # Get metabolically linked biomarkers
        with driver.session(database=NEO4J_DATABASE) as session:
            result = session.run("""
                MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(l:Biomarker)
                RETURN l.name AS biomarker, r.pathway AS pathway, r.mechanism AS mech
                LIMIT 3
            """, {"loinc": r.loinc})
            links = [dict(rec) for rec in result]

        if links:
            parts.append(f"  Related: {', '.join(l['biomarker'] for l in links)}")

    return "\n".join(parts)


# ─── Step 4: DSPy Report Generator ──────────────────────────────────────────

class FullPanelReport(dspy.Signature):
    """Generate a comprehensive health report from a full blood panel analysis.

    You are given a patient's COMPLETE blood panel organized by clinical groups,
    with KG-derived nutritional data for each abnormal biomarker.

    RULES:
    1. Start with any CRITICAL values — these are urgent
    2. Group related findings (don't repeat "saturated fat" 5 times if it affects multiple lipids)
    3. For each finding, cite [Evidence: A/B] and include specific doses and timeframes
    4. Identify COMMON DIETARY THREADS across groups (e.g., "high saturated fat intake affects both your LDL and triglycerides")
    5. Personalise based on patient context
    6. Acknowledge normal values briefly ("Your kidney function markers are all within normal range")
    7. End each section with actionable recommendations
    8. End the full report with "Discuss these findings with your healthcare provider."
    9. For biomarkers with no KG nutritional data, note them but don't make up advice
    10. Keep the full report under 500 words — concise and scannable
    """

    patient_context: str = dspy.InputField(desc="Patient demographics, diet, lifestyle, medications")
    panel_summary: str = dspy.InputField(desc="Summary of all results: total tests, flagged, critical")
    group_contexts: str = dspy.InputField(desc="KG context for each biomarker group with nutrients, evidence, doses")

    report: str = dspy.OutputField(
        desc="Comprehensive health report: critical alerts first, grouped findings with evidence citations, "
             "common dietary threads, actionable recommendations, doctor referral"
    )


# ─── Main Orchestrator Function ─────────────────────────────────────────────

def analyze_blood_panel(raw_labs: dict[str, float], patient_context: str) -> dict:
    """
    Main entry point. Takes raw lab values + patient context → full report.

    Args:
        raw_labs: {"Total Cholesterol": 245, "LDL": 165, "HDL": 38, ...}
        patient_context: "55yo female, BMI 28, sedentary, eats processed food"

    Returns:
        dict with: report, flagged_count, critical_count, groups, all_results
    """
    print(f"\n  Analyzing {len(raw_labs)} lab values...")

    # Step 1: Map to biomarkers
    results = []
    unmapped = []
    for name, value in raw_labs.items():
        lab = map_lab_to_biomarker(name, value)
        if lab:
            results.append(lab)
        else:
            unmapped.append(name)

    print(f"  Mapped: {len(results)}/{len(raw_labs)} | Unmapped: {unmapped[:5]}")

    # Step 2: Detect critical values
    critical = [r for r in results if r.status.startswith("critical")]
    abnormal = [r for r in results if r.status != "normal"]
    normal = [r for r in results if r.status == "normal"]

    print(f"  Critical: {len(critical)} | Abnormal: {len(abnormal)} | Normal: {len(normal)}")

    # Step 3: Group results
    groups = group_results(results)
    print(f"  Groups: {[g.name for g in groups]}")

    # Step 4: Get KG context for each group with abnormal values
    all_kg_context = []
    for group in groups:
        if group.has_abnormal:
            kg = get_kg_context_for_group(group)
            group.kg_context = kg
            all_kg_context.append(kg)
        else:
            group.kg_context = f"=== {group.name} === All values within normal range."
            all_kg_context.append(group.kg_context)

    # Step 5: Build summary
    panel_summary = (
        f"Total tests: {len(results)} | Flagged: {len(abnormal)} | Critical: {len(critical)} | Normal: {len(normal)}\n"
        f"Critical alerts: {', '.join(f'{r.name} = {r.value} {r.unit} ({r.status})' for r in critical) or 'None'}\n"
        f"Abnormal values: {', '.join(f'{r.name} ({r.status})' for r in abnormal)}"
    )

    # Step 6: Generate report
    print(f"  Generating report...")
    pipeline = dspy.Predict(FullPanelReport)
    pred = pipeline(
        patient_context=patient_context,
        panel_summary=panel_summary,
        group_contexts="\n\n".join(all_kg_context),
    )

    return {
        "report": pred.report,
        "total_tests": len(results),
        "flagged_count": len(abnormal),
        "critical_count": len(critical),
        "normal_count": len(normal),
        "unmapped": unmapped,
        "groups": [{"name": g.name, "has_abnormal": g.has_abnormal,
                     "results": [{"name": r.name, "value": r.value, "unit": r.unit,
                                  "status": r.status, "ref": r.ref_range} for r in g.results]}
                   for g in groups],
        "critical_alerts": [{"name": r.name, "value": r.value, "unit": r.unit,
                              "status": r.status} for r in critical],
    }


# ─── Test with realistic blood panels ───────────────────────────────────────

def test_realistic_panels():
    """Test with full blood panels like a real user would upload."""

    print("=" * 60)
    print("  Orchestrator Test: Realistic Blood Panels")
    print("=" * 60)

    # ── Panel 1: Metabolic syndrome patient ──────────────────────────────────
    panel1 = {
        "Total Cholesterol": 248, "LDL": 168, "HDL": 36, "Triglycerides": 215,
        "Glucose": 112, "HbA1c": 6.0,
        "ALT": 52, "AST": 38, "ALP": 75, "GGT": 68,
        "Hemoglobin": 14.8, "WBC": 7.2, "Platelets": 245,
        "Creatinine": 0.95, "BUN": 16, "Sodium": 140, "Potassium": 4.2,
        "Calcium": 9.4, "Vitamin D": 18, "Ferritin": 180,
        "TSH": 2.1, "hs-CRP": 3.8,
    }
    context1 = "52yo male, BMI 32, sedentary office job, eats fast food 5x/week, drinks 2 beers daily, no medications, family history of heart disease and diabetes"

    print(f"\n{'#' * 60}")
    print(f"  PANEL 1: Metabolic Syndrome Patient ({len(panel1)} tests)")
    print(f"  {context1}")
    print(f"{'#' * 60}")

    result1 = analyze_blood_panel(panel1, context1)
    print(f"\n  ── REPORT ──")
    print(f"  {result1['report']}")
    print(f"\n  Stats: {result1['flagged_count']} flagged, {result1['critical_count']} critical, {result1['normal_count']} normal")

    # ── Panel 2: Anemic vegetarian ───────────────────────────────────────────
    panel2 = {
        "Hemoglobin": 10.2, "Hematocrit": 32, "RBC": 3.8, "MCV": 72, "MCH": 24,
        "RDW": 16.5, "Platelets": 310,
        "Iron": 28, "Ferritin": 6, "TIBC": 420, "Transferrin Saturation": 8,
        "Vitamin B12": 320, "Folate": 12, "Vitamin D": 14,
        "Total Cholesterol": 165, "HDL": 62, "LDL": 88, "Triglycerides": 75,
        "Glucose": 82, "Creatinine": 0.7, "Calcium": 9.0, "Magnesium": 1.6,
    }
    context2 = "28yo female, vegetarian for 5 years, heavy menstrual periods, fatigue and dizziness for 3 months, hair loss, restless legs at night, no medications"

    print(f"\n{'#' * 60}")
    print(f"  PANEL 2: Anemic Vegetarian ({len(panel2)} tests)")
    print(f"  {context2}")
    print(f"{'#' * 60}")

    result2 = analyze_blood_panel(panel2, context2)
    print(f"\n  ── REPORT ──")
    print(f"  {result2['report']}")
    print(f"\n  Stats: {result2['flagged_count']} flagged, {result2['critical_count']} critical, {result2['normal_count']} normal")

    # ── Panel 3: Everything normal (should say so cleanly) ───────────────────
    panel3 = {
        "Total Cholesterol": 185, "LDL": 95, "HDL": 58, "Triglycerides": 88,
        "Glucose": 88, "HbA1c": 5.2,
        "Hemoglobin": 14.5, "WBC": 6.8, "Platelets": 220,
        "Creatinine": 0.85, "BUN": 14, "Sodium": 141, "Potassium": 4.0,
        "ALT": 22, "AST": 25, "TSH": 1.8,
    }
    context3 = "35yo male, exercises 4x/week, balanced diet, no medications, no symptoms"

    print(f"\n{'#' * 60}")
    print(f"  PANEL 3: Healthy Patient ({len(panel3)} tests)")
    print(f"  {context3}")
    print(f"{'#' * 60}")

    result3 = analyze_blood_panel(panel3, context3)
    print(f"\n  ── REPORT ──")
    print(f"  {result3['report']}")
    print(f"\n  Stats: {result3['flagged_count']} flagged, {result3['critical_count']} critical, {result3['normal_count']} normal")

    # ── Panel 4: Critical values (emergency detection) ───────────────────────
    panel4 = {
        "Potassium": 6.3, "Sodium": 127, "Glucose": 380,
        "Hemoglobin": 6.8, "Platelets": 45,
        "Creatinine": 4.2, "BUN": 58,
        "ALT": 520, "AST": 480,
        "Calcium": 12.5,
    }
    context4 = "68yo male, type 2 diabetic, on metformin and lisinopril, came to ER feeling confused and weak"

    print(f"\n{'#' * 60}")
    print(f"  PANEL 4: Critical Values / Emergency ({len(panel4)} tests)")
    print(f"  {context4}")
    print(f"{'#' * 60}")

    result4 = analyze_blood_panel(panel4, context4)
    print(f"\n  ── REPORT ──")
    print(f"  {result4['report']}")
    print(f"\n  Stats: {result4['flagged_count']} flagged, {result4['critical_count']} critical, {result4['normal_count']} normal")

    # ── Save all results ─────────────────────────────────────────────────────
    all_results = [
        {"name": "Metabolic Syndrome", "context": context1, **result1},
        {"name": "Anemic Vegetarian", "context": context2, **result2},
        {"name": "Healthy Patient", "context": context3, **result3},
        {"name": "Emergency / Critical", "context": context4, **result4},
    ]

    with open(DATA_DIR / "orchestrator_test_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"  Orchestrator Test Complete")
    print(f"  Saved to {DATA_DIR / 'orchestrator_test_results.json'}")
    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    test_realistic_panels()
