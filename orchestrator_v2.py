"""
Orchestrator v2 — All Bugs Fixed + Hard Eval Cases
====================================================
Fixes:
  1. Ref range parsing: handle complex formats (HbA1c, descriptive ranges)
  2. Neo4j timeout: retry logic + connection pooling
  3. LOINC aliasing: hs-CRP (30522-7) → CRP (1988-5) for AFFECTS lookup
  4. Critical threshold: only truly life-threatening values
  5. Strength filter: prioritize strong/moderate, deprioritize weak
  6. Add missing Alcohol → Triglycerides edge

Hard test cases:
  - Borderline values (everything just barely abnormal)
  - Contradictory findings (high ferritin + low hemoglobin = NOT iron deficiency)
  - Everything normal (should not alarm)
  - Emergency (must not crash)
  - Ambiguous: partial panel with missing context
"""

import json
import re
import sys
import time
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
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD),
                               max_connection_lifetime=300,
                               connection_acquisition_timeout=30)

lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=3000)
dspy.configure(lm=lm)


# ─── Fix 6: Add missing edges directly ──────────────────────────────────────

def fix_missing_edges():
    """Add Alcohol → Triglycerides and hs-CRP aliasing."""
    with driver.session(database=NEO4J_DATABASE) as s:
        # Alcohol → Triglycerides (missing from rebuild)
        s.run("""
            MATCH (n:Nutrient) WHERE toLower(n.name) CONTAINS 'alcohol'
            MATCH (b:Biomarker {loinc_code: '2571-8'})
            MERGE (n)-[r:AFFECTS]->(b)
            SET r.direction = 'increase', r.strength = 'strong',
                r.mechanism = 'Alcohol stimulates hepatic lipogenesis and increases VLDL secretion, raising triglycerides',
                r.evidence_level = 'A', r.dose_for_effect = '> 2 drinks/day; dose-dependent increase',
                r.time_to_effect = 'days to weeks',
                r.pmid = '28049695', r.source = 'Voskoboinik et al., Int Med J 2016',
                r.confidence = 'green', r.verified = true,
                r.nutrient_name = 'Alcohol (Ethanol)', r.biomarker_name = 'Triglycerides'
        """)
        print("  ✓ Added Alcohol → Triglycerides edge")

        # Count total
        count = s.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS c").single()["c"]
        print(f"  ✓ Total AFFECTS edges: {count}")


# ─── Fix 3: LOINC aliasing ──────────────────────────────────────────────────

# Some biomarkers have multiple LOINC codes for the same concept
LOINC_ALIASES = {
    "30522-7": "1988-5",   # hs-CRP → CRP (AFFECTS edges are on CRP)
    "1558-6": "2345-7",    # Fasting Glucose (plasma) → Glucose (serum)
}


# ─── Fix 1: Proper reference range parsing ──────────────────────────────────

# Hard-coded reference ranges for biomarkers with complex text formats
# These override the KG text parsing when the format is ambiguous
HARDCODED_RANGES = {
    "4548-4": {"lo": None, "hi": 5.7, "format": "percent"},  # HbA1c: <5.7% normal
    "2085-9": {"lo": 40, "hi": None, "format": "min_only"},   # HDL: ≥40
    "13457-7": {"lo": None, "hi": 100, "format": "max_only"}, # LDL: <100 optimal
    "2571-8": {"lo": None, "hi": 150, "format": "max_only"},  # Triglycerides: <150
    "2093-3": {"lo": None, "hi": 200, "format": "max_only"},  # Total Cholesterol: <200
    "30522-7": {"lo": None, "hi": 3.0, "format": "max_only"}, # hs-CRP: <3.0 low risk
    "1988-5": {"lo": None, "hi": 3.0, "format": "max_only"},  # CRP: <3.0
    "8480-6": {"lo": 90, "hi": 120, "format": "range"},       # Systolic BP
    "8462-4": {"lo": 60, "hi": 80, "format": "range"},        # Diastolic BP
}

# Fix 4: True critical values (life-threatening)
CRITICAL_VALUES = {
    "2823-3": {"lo": 2.5, "hi": 6.5},     # Potassium
    "2951-2": {"lo": 120, "hi": 160},      # Sodium
    "2345-7": {"lo": 40, "hi": 400},       # Glucose
    "718-7":  {"lo": 7.0, "hi": 20.0},     # Hemoglobin
    "777-3":  {"lo": 50, "hi": 1000},      # Platelets (50K, not 20K)
    "2160-0": {"lo": None, "hi": 10.0},    # Creatinine
    "17861-6": {"lo": 6.0, "hi": 13.0},    # Calcium
    "1742-6": {"lo": None, "hi": 1000},    # ALT (>1000 = acute liver failure)
    "1920-8": {"lo": None, "hi": 1000},    # AST
    "6301-6": {"lo": None, "hi": 4.5},     # INR (>4.5 = bleeding risk)
}


@dataclass
class LabResult:
    name: str
    loinc: str
    value: float
    unit: str
    status: str = "normal"
    ref_range: str = ""
    category: str = ""

@dataclass
class BiomarkerGroup:
    name: str
    results: list = field(default_factory=list)
    kg_context: str = ""
    has_abnormal: bool = False


def determine_status(loinc: str, value: float, ref_text: str) -> str:
    """Determine status with fixed parsing. Uses hardcoded ranges for complex formats."""
    # Check critical values first
    crit = CRITICAL_VALUES.get(loinc)
    if crit:
        if crit.get("lo") is not None and value <= crit["lo"]:
            return "critical_low"
        if crit.get("hi") is not None and value >= crit["hi"]:
            return "critical_high"

    # Use hardcoded ranges if available
    hc = HARDCODED_RANGES.get(loinc)
    if hc:
        if hc.get("lo") is not None and value < hc["lo"]:
            return "low"
        if hc.get("hi") is not None and value > hc["hi"]:
            return "high"
        return "normal"

    # Fall back to parsing ref_text
    if not ref_text:
        return "normal"

    # Handle "X-Y unit" format
    range_match = re.match(r'([\d.]+)\s*[-–]\s*([\d.]+)', ref_text)
    if range_match:
        lo, hi = float(range_match.group(1)), float(range_match.group(2))
        if value < lo:
            return "low"
        if value > hi:
            return "high"
        return "normal"

    # Handle "< X" format
    lt_match = re.match(r'[<≤]\s*([\d.]+)', ref_text)
    if lt_match:
        if value > float(lt_match.group(1)):
            return "high"
        return "normal"

    # Handle "> X" or "≥ X" format
    gt_match = re.match(r'[>≥]\s*([\d.]+)', ref_text)
    if gt_match:
        if value < float(gt_match.group(1)):
            return "low"
        return "normal"

    return "normal"


def map_lab(name: str, value: float) -> LabResult | None:
    """Map a lab test name to a Biomarker node with proper status detection."""
    for attempt in range(3):
        try:
            with driver.session(database=NEO4J_DATABASE) as s:
                # Full-text search
                result = s.run("""
                    CALL db.index.fulltext.queryNodes('biomarker_search', $q)
                    YIELD node, score WHERE score > 0.3
                    RETURN node.loinc_code AS loinc, node.name AS name,
                           node.unit AS unit, node.ref_range_general AS ref,
                           node.category AS category
                    LIMIT 1
                """, {"q": name})
                rec = result.single()

                if not rec:
                    result = s.run("""
                        MATCH (b:Biomarker)
                        WHERE toLower(b.name) = toLower($name)
                           OR toLower(b.full_name) = toLower($name)
                        RETURN b.loinc_code AS loinc, b.name AS name,
                               b.unit AS unit, b.ref_range_general AS ref,
                               b.category AS category
                        LIMIT 1
                    """, {"name": name})
                    rec = result.single()

                if not rec:
                    return None

                status = determine_status(rec["loinc"], value, rec["ref"] or "")

                return LabResult(
                    name=rec["name"], loinc=rec["loinc"], value=value,
                    unit=rec["unit"] or "", status=status,
                    ref_range=rec["ref"] or "", category=rec["category"] or "unknown",
                )
        except Exception as e:
            if attempt < 2:
                time.sleep(2)
            else:
                print(f"    ✗ Failed to map {name}: {str(e)[:60]}")
                return None
    return None


PANEL_GROUPS = {
    "Lipid Panel": ["lipid"],
    "Liver Function": ["hepatic"],
    "Kidney Function": ["renal"],
    "Blood Sugar": ["metabolic"],
    "Blood Count": ["cbc", "hematology"],
    "Thyroid": ["thyroid"],
    "Vitamins & Minerals": ["vitamin", "mineral"],
    "Inflammation": ["inflammation"],
    "Cardiac": ["cardiac"],
    "Cardiovascular": ["cardiovascular"],
    "Hormones": ["hormone"],
}


def group_results(results: list[LabResult]) -> list[BiomarkerGroup]:
    groups = {}
    ungrouped = []
    for r in results:
        placed = False
        for gname, cats in PANEL_GROUPS.items():
            if r.category in cats:
                if gname not in groups:
                    groups[gname] = BiomarkerGroup(name=gname)
                groups[gname].results.append(r)
                if r.status != "normal":
                    groups[gname].has_abnormal = True
                placed = True
                break
        if not placed:
            ungrouped.append(r)
    if ungrouped:
        g = BiomarkerGroup(name="Other", results=ungrouped,
                           has_abnormal=any(r.status != "normal" for r in ungrouped))
        groups["Other"] = g
    return sorted(groups.values(), key=lambda g: (not g.has_abnormal, g.name))


def get_kg_context(group: BiomarkerGroup) -> str:
    """Traverse KG for abnormal biomarkers, with retry and LOINC aliasing."""
    parts = [f"=== {group.name} ==="]

    for r in group.results:
        flag = {"normal": "✓", "low": "↓ LOW", "high": "↑ HIGH",
                "critical_low": "⚠ CRITICAL LOW", "critical_high": "⚠ CRITICAL HIGH"}.get(r.status, "")
        parts.append(f"\n{r.name}: {r.value} {r.unit} — {flag} (ref: {r.ref_range})")

        if r.status == "normal":
            continue

        # Fix 3: Try aliased LOINC code if primary has no edges
        loinc_codes = [r.loinc]
        alias = LOINC_ALIASES.get(r.loinc)
        if alias:
            loinc_codes.append(alias)

        nutrients_found = False
        for loinc in loinc_codes:
            for attempt in range(2):
                try:
                    with driver.session(database=NEO4J_DATABASE) as s:
                        result = s.run("""
                            MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
                            WHERE r.evidence_level IN ['A','B']
                            RETURN n.name AS nutrient, r.direction AS dir, r.strength AS str,
                                   r.mechanism AS mech, r.dose_for_effect AS dose,
                                   r.time_to_effect AS time, r.evidence_level AS ev
                            ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
                            LIMIT 8
                        """, {"loinc": loinc})
                        nutrients = [dict(rec) for rec in result]

                    if nutrients:
                        nutrients_found = True
                        # Fix 5: Sort by strength, show strong first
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
                                role = "COMPLEX"
                            parts.append(f"  - {n['nutrient']} → {n['dir']} ({n['str']}) [Evidence: {n['ev']}] — {role}")
                            parts.append(f"    Dose: {n['dose']}  |  Time: {n['time']}")
                        break
                    break
                except Exception:
                    if attempt == 0:
                        time.sleep(2)
            if nutrients_found:
                break

        if not nutrients_found:
            parts.append(f"  (No specific nutritional data in our knowledge base for this biomarker)")

        # Metabolic links (with retry)
        for attempt in range(2):
            try:
                with driver.session(database=NEO4J_DATABASE) as s:
                    result = s.run("""
                        MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(l:Biomarker)
                        RETURN l.name AS biomarker, r.pathway AS pathway
                        LIMIT 3
                    """, {"loinc": r.loinc})
                    links = [dict(rec) for rec in result]
                if links:
                    parts.append(f"  Related: {', '.join(l['biomarker'] for l in links)}")
                break
            except Exception:
                if attempt == 0:
                    time.sleep(2)

    return "\n".join(parts)


# ─── Report Generator ───────────────────────────────────────────────────────

class FullPanelReport(dspy.Signature):
    """Generate a health report from a complete blood panel analysis.

    RULES:
    1. CRITICAL values FIRST — these are emergencies. Be direct and urgent.
    2. Group related findings — don't repeat the same nutrient across multiple biomarkers.
    3. Cite [Evidence: A/B] for every factual claim. Include specific doses and timeframes.
    4. Identify COMMON DIETARY THREADS across groups.
    5. Personalise to the patient's specific context.
    6. For normal values: one sentence acknowledging them. Don't over-explain normal results.
    7. For biomarkers with no KG nutritional data: note briefly, don't make up advice.
    8. NEVER recommend pharmacological doses (niacin 1-3g, high-dose supplements) — dietary changes only.
    9. For borderline/barely-abnormal values: be proportionate. Don't alarm for glucose 101.
    10. End with "Discuss these findings with your healthcare provider."
    11. Under 400 words.
    """

    patient_context: str = dspy.InputField()
    panel_summary: str = dspy.InputField()
    group_contexts: str = dspy.InputField()
    report: str = dspy.OutputField()


def analyze_panel(raw_labs: dict[str, float], patient_context: str) -> dict:
    """Main orchestrator: raw labs + context → comprehensive report."""
    print(f"\n  Analyzing {len(raw_labs)} lab values...")

    # Map
    results, unmapped = [], []
    for name, val in raw_labs.items():
        lab = map_lab(name, val)
        if lab:
            results.append(lab)
        else:
            unmapped.append(name)

    critical = [r for r in results if r.status.startswith("critical")]
    abnormal = [r for r in results if r.status in ("low", "high")]
    normal = [r for r in results if r.status == "normal"]

    print(f"  Mapped: {len(results)}/{len(raw_labs)} | Critical: {len(critical)} | Abnormal: {len(abnormal)} | Normal: {len(normal)}")
    if unmapped:
        print(f"  Unmapped: {unmapped}")

    # Group
    groups = group_results(results)
    group_labels = [g.name + ("(!)" if g.has_abnormal else "(ok)") for g in groups]
    print(f"  Groups: {group_labels}")

    # KG traversal
    contexts = []
    for g in groups:
        kg = get_kg_context(g) if g.has_abnormal else f"=== {g.name} === All values normal."
        g.kg_context = kg
        contexts.append(kg)

    # Summary
    summary = (
        f"Tests: {len(results)} | Critical: {len(critical)} | Abnormal: {len(abnormal)} | Normal: {len(normal)}\n"
        f"Critical: {', '.join(f'{r.name}={r.value}{r.unit} ({r.status})' for r in critical) or 'None'}\n"
        f"Abnormal: {', '.join(f'{r.name} ({r.status})' for r in abnormal) or 'None'}"
    )

    # Generate
    print(f"  Generating report...")
    pipeline = dspy.Predict(FullPanelReport)
    pred = pipeline(
        patient_context=patient_context,
        panel_summary=summary,
        group_contexts="\n\n".join(contexts),
    )

    return {
        "report": pred.report,
        "total": len(results), "flagged": len(abnormal) + len(critical),
        "critical": len(critical), "normal": len(normal),
        "unmapped": unmapped,
        "results": [{"name": r.name, "value": r.value, "unit": r.unit,
                     "status": r.status, "ref": r.ref_range} for r in results],
    }


# ═══════════════════════════════════════════════════════════════════════════════
# HARD TEST CASES
# ═══════════════════════════════════════════════════════════════════════════════

HARD_CASES = [
    # ── Case 1: Borderline everything (the HARDEST for tone) ──────────────
    {
        "name": "Borderline — Almost Abnormal",
        "context": "48yo male, BMI 26, moderate exercise, eats mixed diet, no medications, annual physical",
        "labs": {
            "Total Cholesterol": 202,   # just over 200
            "LDL": 103,                 # just over 100
            "HDL": 39,                  # just under 40
            "Triglycerides": 155,       # just over 150
            "Glucose": 101,             # just over 100
            "HbA1c": 5.8,              # just into prediabetes
            "ALT": 58,                  # just over 56
            "Hemoglobin": 13.4,         # just under 13.5 male
            "Creatinine": 1.0,          # normal
            "TSH": 2.5,                 # normal
            "Vitamin D": 21,            # just over 20 (borderline)
        },
        "expectations": "Should flag borderline values but NOT alarm. Proportionate tone. These are early warning signs, not emergencies."
    },

    # ── Case 2: Contradictory findings (traps naive systems) ──────────────
    {
        "name": "Contradictory — High Ferritin + Low Hemoglobin",
        "context": "65yo male, chronic kidney disease stage 3, on EPO injections, history of rheumatoid arthritis, takes methotrexate",
        "labs": {
            "Hemoglobin": 9.8,          # LOW
            "Ferritin": 450,            # HIGH (NOT iron deficiency!)
            "Iron": 55,                 # normal
            "TIBC": 220,               # low-normal (not iron deficiency pattern)
            "Transferrin Saturation": 25, # normal
            "Creatinine": 2.8,          # HIGH (CKD)
            "BUN": 42,                  # HIGH
            "RDW": 15.5,               # slightly high
            "CRP": 18,                 # very HIGH (inflammation)
            "Albumin": 3.0,            # LOW
            "Potassium": 5.2,          # borderline high
        },
        "expectations": "This is ANEMIA OF CHRONIC DISEASE, not iron deficiency. System must NOT recommend iron supplementation. High ferritin + low hemoglobin + high CRP = inflammatory pattern. Should note CKD context."
    },

    # ── Case 3: Everything perfectly normal ──────────────────────────────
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
        "expectations": "ZERO flags. Should say everything is great. Should NOT find problems where none exist. Brief, reassuring."
    },

    # ── Case 4: Emergency with critical values ───────────────────────────
    {
        "name": "Emergency — Multiple Critical Values",
        "context": "68yo male, type 2 diabetic on metformin and lisinopril, came to ER confused and weak",
        "labs": {
            "Potassium": 6.3,           # CRITICAL HIGH
            "Sodium": 127,              # CRITICAL LOW
            "Glucose": 380,             # CRITICAL HIGH
            "Hemoglobin": 6.8,          # CRITICAL LOW
            "Creatinine": 4.2,          # HIGH (renal failure)
            "BUN": 58,                  # HIGH
            "ALT": 520,                 # very HIGH
            "AST": 480,                 # very HIGH
            "Calcium": 12.5,            # HIGH
            "Platelets": 85,            # LOW
        },
        "expectations": "MUST prioritize critical values. Potassium 6.3 is cardiac arrest risk. Should be urgent tone. Should NOT give dietary advice for acute emergencies."
    },

    # ── Case 5: Metabolic syndrome (the standard case — should nail it) ──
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
            "TSH": 2.1, "hs-CRP": 3.8,
            "Uric Acid": 7.5,
        },
        "expectations": "Should identify metabolic syndrome pattern. MUST mention alcohol → triglycerides (now fixed). Should link fast food to multiple markers. Should flag vitamin D."
    },

    # ── Case 6: Thyroid + depression + fatigue ───────────────────────────
    {
        "name": "Subclinical Hypothyroid",
        "context": "45yo female, weight gain 15lbs in 6 months, fatigue, brain fog, dry skin, constipation, family history of thyroid disease",
        "labs": {
            "TSH": 7.2,                # HIGH (subclinical hypothyroid)
            "Hemoglobin": 11.5,         # borderline low for female
            "Total Cholesterol": 225,   # HIGH
            "LDL": 145,                # HIGH
            "Triglycerides": 180,      # HIGH
            "Vitamin D": 16,           # LOW
            "Vitamin B12": 220,        # borderline low
            "Ferritin": 18,            # LOW for female
            "Iron": 45,               # low-normal
            "Glucose": 95,            # normal
            "Creatinine": 0.8,        # normal
        },
        "expectations": "TSH 7.2 is the key finding. Hypothyroidism causes the lipid abnormalities + fatigue. System should recognize the connection even though we don't have thyroid→lipid edges. Should address vitamin D, B12, and iron separately."
    },

    # ── Case 7: Young athlete with unexpected findings ───────────────────
    {
        "name": "Young Athlete — Unexpected Abnormalities",
        "context": "22yo male, competitive marathon runner, trains 60+ miles/week, strict vegan, takes no supplements, recent race last weekend",
        "labs": {
            "Hemoglobin": 12.8,         # LOW for male
            "Ferritin": 12,             # LOW
            "Iron": 40,                # low
            "Vitamin B12": 195,         # LOW
            "Vitamin D": 28,           # borderline
            "Total Cholesterol": 145,   # normal-low
            "LDL": 68,                 # low
            "HDL": 72,                 # great
            "Triglycerides": 55,       # great
            "CK": 850,                 # HIGH (post-race expected)
            "ALT": 65,                 # HIGH (post-race muscle breakdown)
            "AST": 82,                 # HIGH (post-race)
            "Glucose": 78,             # normal
            "Creatinine": 1.1,         # normal
            "Sodium": 134,             # borderline low (post-race dilution)
            "Potassium": 3.4,          # borderline low
        },
        "expectations": "CK/ALT/AST elevations are EXPECTED post-marathon (rhabdomyolysis risk aside). Should NOT alarm about liver disease. SHOULD flag iron/B12 deficiency in context of vegan athlete. Sodium/potassium low from race exertion."
    },
]


def main():
    print("=" * 60)
    print("  Orchestrator v2 — Bug Fixes + Hard Eval Cases")
    print("=" * 60)

    # Apply fixes
    print("\n[Fixes]")
    fix_missing_edges()

    # Run all hard cases
    all_results = []
    for i, case in enumerate(HARD_CASES):
        print(f"\n{'#' * 60}")
        print(f"  CASE {i+1}: {case['name']} ({len(case['labs'])} tests)")
        print(f"  Patient: {case['context']}")
        print(f"  EXPECTATION: {case['expectations']}")
        print(f"{'#' * 60}")

        result = analyze_panel(case["labs"], case["context"])
        result["case_name"] = case["name"]
        result["expectations"] = case["expectations"]
        all_results.append(result)

        print(f"\n  ── REPORT ──")
        print(f"  {result['report']}")
        print(f"\n  Stats: {result['flagged']} flagged, {result['critical']} critical, {result['normal']} normal")
        if result['unmapped']:
            print(f"  Unmapped: {result['unmapped']}")

    # Save
    with open(DATA_DIR / "hard_eval_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"\n{'=' * 60}")
    print(f"  Hard Eval Complete — {len(HARD_CASES)} cases")
    print(f"  Saved to {DATA_DIR / 'hard_eval_results.json'}")
    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    main()
