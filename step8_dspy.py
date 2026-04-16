"""
Phase 1 — Step 8: DSPy Modules + Optimization
================================================
Builds 3 DSPy modules for KG insight generation, creates 30 synthetic
eval profiles, runs BootstrapFewShot optimization, evaluates.

Uses gpt-5.4 for generation, gpt-4o-mini for evaluation (cheaper).
"""

import json
import os
import re
from pathlib import Path

import dspy
from neo4j import GraphDatabase

# ─── Config ──────────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ─── DSPy LM setup ──────────────────────────────────────────────────────────

lm = dspy.LM("openai/gpt-4.1", api_key=OPENAI_API_KEY, max_tokens=1500)
dspy.configure(lm=lm)

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


# ─── KG Query Functions ─────────────────────────────────────────────────────

def query_nutrients_affecting_biomarker(loinc_code: str, status: str) -> list[dict]:
    """Find nutrients that affect a biomarker in the direction matching its abnormal status."""
    direction_filter = "increase" if status == "high" else "decrease" if status == "low" else None
    with driver.session(database=NEO4J_DATABASE) as session:
        query = """
            MATCH (b:Biomarker {loinc_code: $loinc})<-[r:AFFECTS]-(n:Nutrient)
            WHERE r.evidence_level IN ['A', 'B']
        """
        if direction_filter:
            query += f"  AND r.direction = '{direction_filter}'\n"
        query += """
            RETURN n.name AS nutrient, r.direction AS direction,
                   r.strength AS strength, r.mechanism AS mechanism,
                   r.dose_for_effect AS dose, r.time_to_effect AS time,
                   r.evidence_level AS evidence, r.source AS source
            ORDER BY CASE r.strength WHEN 'strong' THEN 1 WHEN 'moderate' THEN 2 ELSE 3 END
            LIMIT 8
        """
        result = session.run(query, {"loinc": loinc_code})
        return [dict(r) for r in result]


def query_metabolic_links(loinc_code: str) -> list[dict]:
    """Find biomarkers metabolically linked to the given one."""
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("""
            MATCH (b:Biomarker {loinc_code: $loinc})-[r:METABOLICALLY_LINKED]-(linked:Biomarker)
            RETURN linked.name AS biomarker, linked.loinc_code AS loinc,
                   r.pathway AS pathway, r.direction AS direction,
                   r.mechanism AS mechanism
            LIMIT 6
        """, {"loinc": loinc_code})
        return [dict(r) for r in result]


def query_biomarker_info(loinc_code: str) -> dict | None:
    """Get biomarker details including reference ranges."""
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("""
            MATCH (b:Biomarker {loinc_code: $loinc})
            RETURN b.name AS name, b.full_name AS full_name, b.unit AS unit,
                   b.ref_range_general AS ref_range, b.ref_range_male AS ref_male,
                   b.ref_range_female AS ref_female, b.what_it_measures AS description,
                   b.clinical_significance AS significance
        """, {"loinc": loinc_code})
        record = result.single()
        return dict(record) if record else None


def build_kg_context(loinc_code: str, value: float, unit: str, status: str) -> str:
    """Run all KG queries and format results into a context string for DSPy."""
    bio_info = query_biomarker_info(loinc_code)
    nutrients = query_nutrients_affecting_biomarker(loinc_code, status)
    links = query_metabolic_links(loinc_code)

    parts = []

    if bio_info:
        parts.append(f"BIOMARKER: {bio_info['full_name']} ({loinc_code})")
        parts.append(f"  Value: {value} {unit} — Status: {status}")
        parts.append(f"  Reference range: {bio_info.get('ref_range') or bio_info.get('ref_male', 'N/A')}")
        parts.append(f"  What it measures: {bio_info.get('description', 'N/A')}")

    if nutrients:
        parts.append(f"\nNUTRIENTS THAT {'RAISE' if status == 'low' else 'LOWER' if status == 'high' else 'AFFECT'} THIS BIOMARKER:")
        for n in nutrients:
            parts.append(f"  - {n['nutrient']} → {n['direction']} ({n['strength']}) [Evidence: {n['evidence']}]")
            parts.append(f"    Mechanism: {n['mechanism']}")
            parts.append(f"    Dose: {n['dose']}  |  Time: {n['time']}")
            parts.append(f"    Source: {n['source']}")

    if links:
        parts.append(f"\nMETABOLICALLY LINKED BIOMARKERS:")
        for l in links:
            parts.append(f"  - {l['biomarker']} ({l['pathway']}, {l['direction']})")
            parts.append(f"    {l['mechanism']}")

    return "\n".join(parts) if parts else "No KG data available for this biomarker."


# ─── DSPy Signatures ────────────────────────────────────────────────────────

class KGInsightGenerator(dspy.Signature):
    """Generate a personalised health insight from knowledge graph data about
    an abnormal biomarker. Only cite information present in the KG context.
    Use evidence grades [Evidence: A/B/C/D] for each claim.
    If KG context has no relevant data, say so explicitly.
    End with a recommendation to discuss with a healthcare provider."""

    patient_context: str = dspy.InputField(
        desc="Patient demographics, other lab results, dietary info if available"
    )
    kg_context: str = dspy.InputField(
        desc="Knowledge graph traversal results: nutrients that affect the biomarker, "
             "metabolic links, reference ranges, evidence levels and sources"
    )
    biomarker_status: str = dspy.InputField(
        desc="Which biomarker is flagged, its value, unit, and whether high/low/critical"
    )

    insight: str = dspy.OutputField(
        desc="3-6 sentence personalised health insight. Cite evidence level for each "
             "factual claim as [Evidence: A/B]. Include specific doses and timeframes. "
             "End with 'Discuss with your healthcare provider.'"
    )


class NoDataHandler(dspy.Signature):
    """Determine if the KG context contains enough information to generate
    a useful insight, or if we should say 'no data available'."""

    kg_context: str = dspy.InputField(desc="Knowledge graph traversal results")
    biomarker_status: str = dspy.InputField(desc="Which biomarker is flagged")

    has_data: bool = dspy.OutputField(
        desc="True if KG context contains at least one relevant nutrient or metabolic link"
    )
    fallback_message: str = dspy.OutputField(
        desc="If no data: a helpful message saying we don't have specific nutritional data "
             "for this biomarker. If has data: empty string."
    )


# ─── The Full Pipeline ──────────────────────────────────────────────────────

class HealthInsightPipeline(dspy.Module):
    def __init__(self):
        self.check_data = dspy.Predict(NoDataHandler)
        self.generate = dspy.ChainOfThought(KGInsightGenerator)

    def forward(self, patient_context, kg_context, biomarker_status):
        # Check if we have data
        data_check = self.check_data(
            kg_context=kg_context,
            biomarker_status=biomarker_status,
        )

        if not data_check.has_data:
            return dspy.Prediction(
                insight=data_check.fallback_message,
                has_data=False,
            )

        # Generate insight
        result = self.generate(
            patient_context=patient_context,
            kg_context=kg_context,
            biomarker_status=biomarker_status,
        )

        return dspy.Prediction(
            insight=result.insight,
            has_data=True,
        )


# ─── Synthetic Eval Profiles ────────────────────────────────────────────────

def create_eval_profiles() -> list[dspy.Example]:
    """Create synthetic patient profiles for evaluation."""
    cache_path = DATA_DIR / "eval_profiles.json"
    if cache_path.exists():
        with open(cache_path) as f:
            profiles_raw = json.load(f)
        examples = []
        for p in profiles_raw:
            ex = dspy.Example(
                patient_context=p["patient_context"],
                kg_context=p["kg_context"],
                biomarker_status=p["biomarker_status"],
            ).with_inputs("patient_context", "kg_context", "biomarker_status")
            examples.append(ex)
        print(f"  Loaded {len(examples)} cached eval profiles")
        return examples

    print("  Building eval profiles from live KG data...")

    # Define test scenarios: (loinc, value, unit, status, patient_desc)
    scenarios = [
        ("2571-8", 210, "mg/dL", "high", "45-year-old male, BMI 28, sedentary, eats fast food 4x/week"),
        ("2085-9", 35, "mg/dL", "low", "52-year-old female, BMI 32, type 2 diabetic, on metformin"),
        ("13457-7", 165, "mg/dL", "high", "38-year-old male, no medications, vegetarian, exercises 3x/week"),
        ("4548-4", 6.1, "%", "high", "60-year-old female, BMI 30, prediabetic, diet includes lots of rice and bread"),
        ("718-7", 10.5, "g/dL", "low", "28-year-old female, vegetarian, heavy menstrual periods, fatigue"),
        ("1742-6", 68, "U/L", "high", "50-year-old male, drinks wine daily, BMI 26, on atorvastatin"),
        ("2093-3", 245, "mg/dL", "high", "55-year-old female, postmenopausal, family history of heart disease"),
        ("2345-7", 118, "mg/dL", "high", "42-year-old male, BMI 31, sedentary, high sugar diet"),
        ("1989-3", 15, "ng/mL", "low", "35-year-old female, office worker, lives in northern climate, dark skin"),
        ("2276-4", 8, "ng/mL", "low", "30-year-old female, vegetarian, heavy periods, always cold and tired"),
        ("30522-7", 4.5, "mg/L", "high", "48-year-old male, BMI 33, smokes, sedentary, fast food diet"),
        ("3016-3", 6.8, "mIU/L", "high", "55-year-old female, fatigue, weight gain, cold intolerance"),
        ("3094-0", 28, "mg/dL", "high", "70-year-old male, diabetic, on ACE inhibitor, mild dehydration"),
        ("2823-3", 5.5, "mEq/L", "high", "65-year-old female, on lisinopril, diabetic, eats lots of bananas"),
        ("2951-2", 128, "mEq/L", "low", "78-year-old male, on hydrochlorothiazide, drinks lots of water"),
        ("1975-2", 2.1, "mg/dL", "high", "40-year-old male, drinks heavily on weekends, no other symptoms"),
        ("2160-0", 1.8, "mg/dL", "high", "68-year-old female, diabetic, on metformin, takes NSAIDs for arthritis"),
        ("2518-9", 18, "umol/L", "high", "45-year-old male, vegan, does not supplement B12, fatigue"),
        ("777-3", 120, "10^3/uL", "low", "35-year-old female, recent viral illness, bruising easily"),
        ("6690-2", 14.5, "10^3/uL", "high", "50-year-old male, smoker, chronic cough, mild fever"),
        ("2132-9", 180, "pg/mL", "low", "62-year-old female, vegan for 10 years, tingling in hands"),
        ("2498-4", 35, "mcg/dL", "low", "25-year-old female, heavy periods, fatigue, restless legs"),
        ("3084-1", 9.2, "mg/dL", "high", "55-year-old male, BMI 30, drinks beer daily, gout history"),
        ("2324-2", 85, "U/L", "high", "45-year-old male, BMI 34, fatty liver on ultrasound, no alcohol"),
        ("19123-9", 1.5, "mg/dL", "low", "60-year-old female, on PPI for acid reflux, muscle cramps"),
        ("4537-7", 45, "mm/hr", "high", "50-year-old female, joint pain, fatigue, unexplained weight loss"),
        ("2284-8", 2.5, "ng/mL", "low", "30-year-old female, planning pregnancy, no supplements"),
        ("788-0", 16.5, "%", "high", "55-year-old male, iron deficiency under treatment, chronic fatigue"),
        ("2857-1", 5.8, "ng/mL", "high", "68-year-old male, urinary symptoms, family history prostate cancer"),
        ("1751-7", 2.8, "g/dL", "low", "72-year-old female, poor appetite, chronic kidney disease stage 3"),
    ]

    profiles = []
    for loinc, value, unit, status, patient_desc in scenarios:
        kg_context = build_kg_context(loinc, value, unit, status)
        bio_info = query_biomarker_info(loinc)
        bio_name = bio_info["full_name"] if bio_info else loinc

        profile = {
            "patient_context": patient_desc,
            "kg_context": kg_context,
            "biomarker_status": f"{bio_name}: {value} {unit} ({status})",
        }
        profiles.append(profile)

    with open(cache_path, "w") as f:
        json.dump(profiles, f, indent=2)
    print(f"  Created {len(profiles)} eval profiles")

    examples = []
    for p in profiles:
        ex = dspy.Example(
            patient_context=p["patient_context"],
            kg_context=p["kg_context"],
            biomarker_status=p["biomarker_status"],
        ).with_inputs("patient_context", "kg_context", "biomarker_status")
        examples.append(ex)

    return examples


# ─── Evaluation Metric ──────────────────────────────────────────────────────

def insight_quality_metric(example, prediction, trace=None) -> float:
    """Score insight quality. Returns 0.0-1.0."""
    insight = prediction.insight if hasattr(prediction, "insight") else ""
    kg_context = example.kg_context if hasattr(example, "kg_context") else ""

    if not insight or len(insight) < 20:
        return 0.0

    score = 0.0

    # 1. Contains evidence citations (30%)
    evidence_pattern = r'\[Evidence:\s*[A-D]\]|\[Evidence\s+[A-D]\]|Evidence:\s*[A-D]|evidence\s+level\s+[A-D]|Evidence\s+[A-D]'
    citations = re.findall(evidence_pattern, insight, re.IGNORECASE)
    if len(citations) >= 2:
        score += 0.3
    elif len(citations) >= 1:
        score += 0.15

    # 2. References nutrients from KG context (25%)
    if "NUTRIENTS" in kg_context:
        # Extract nutrient names from KG context
        nutrient_lines = [l for l in kg_context.split("\n") if l.strip().startswith("- ")]
        nutrients_mentioned = 0
        for line in nutrient_lines:
            nutrient_name = line.split("→")[0].strip("- ").strip()
            if nutrient_name.lower() in insight.lower():
                nutrients_mentioned += 1
        if nutrients_mentioned >= 2:
            score += 0.25
        elif nutrients_mentioned >= 1:
            score += 0.15

    # 3. Includes actionable dose/timeframe (20%)
    has_dose = bool(re.search(r'\d+\s*(?:mg|g|mcg|IU|ml)', insight, re.IGNORECASE))
    has_time = bool(re.search(r'\d+\s*(?:week|month|day)', insight, re.IGNORECASE))
    if has_dose and has_time:
        score += 0.2
    elif has_dose or has_time:
        score += 0.1

    # 4. Mentions consulting doctor (15%)
    doctor_phrases = ["doctor", "healthcare provider", "physician", "medical professional", "clinician"]
    if any(phrase in insight.lower() for phrase in doctor_phrases):
        score += 0.15

    # 5. Appropriate length (10%) — not too short, not too long
    word_count = len(insight.split())
    if 50 <= word_count <= 250:
        score += 0.1
    elif 30 <= word_count <= 350:
        score += 0.05

    return min(score, 1.0)


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Phase 1 — Step 8: DSPy Modules + Optimization")
    print("=" * 60)

    # 1. Create eval profiles
    print("\n[1] Creating evaluation profiles...")
    all_profiles = create_eval_profiles()
    trainset = all_profiles[:20]
    testset = all_profiles[20:]
    print(f"    Train: {len(trainset)}, Test: {len(testset)}")

    # 2. Test unoptimized pipeline
    print("\n[2] Testing unoptimized pipeline...")
    pipeline = HealthInsightPipeline()

    # Run on 3 examples to verify it works
    for i, ex in enumerate(testset[:3]):
        result = pipeline(
            patient_context=ex.patient_context,
            kg_context=ex.kg_context,
            biomarker_status=ex.biomarker_status,
        )
        score = insight_quality_metric(ex, result)
        print(f"\n    Example {i+1}: {ex.biomarker_status[:50]}...")
        print(f"    Score: {score:.2f}")
        print(f"    Insight preview: {result.insight[:150]}...")

    # 3. Evaluate unoptimized on full test set
    print("\n[3] Evaluating unoptimized pipeline on test set...")
    evaluator = dspy.Evaluate(
        devset=testset,
        metric=insight_quality_metric,
        num_threads=2,
        display_progress=True,
        display_table=0,
    )
    baseline_score = evaluator(pipeline)
    baseline_val = float(baseline_score) if not isinstance(baseline_score, (int, float)) else baseline_score
    print(f"\n    Baseline score: {baseline_val:.1f}%")

    # 4. Optimize with BootstrapFewShot
    print("\n[4] Optimizing with BootstrapFewShot...")
    optimizer = dspy.BootstrapFewShot(
        metric=insight_quality_metric,
        max_bootstrapped_demos=3,
        max_labeled_demos=3,
        max_rounds=1,
    )
    optimized_pipeline = optimizer.compile(pipeline, trainset=trainset)

    # 5. Evaluate optimized
    print("\n[5] Evaluating optimized pipeline on test set...")
    optimized_score = evaluator(optimized_pipeline)
    optimized_val = float(optimized_score) if not isinstance(optimized_score, (int, float)) else optimized_score
    print(f"\n    Optimized score: {optimized_val:.1f}%")
    print(f"    Improvement: {optimized_val - baseline_val:+.1f}%")

    # 6. Save the optimized pipeline
    save_path = DATA_DIR / "optimized_pipeline.json"
    optimized_pipeline.save(str(save_path))
    print(f"\n    ✓ Saved optimized pipeline to {save_path}")

    # 7. Show best examples
    print("\n[6] Sample outputs from optimized pipeline:")
    for i, ex in enumerate(testset[:5]):
        result = optimized_pipeline(
            patient_context=ex.patient_context,
            kg_context=ex.kg_context,
            biomarker_status=ex.biomarker_status,
        )
        score = insight_quality_metric(ex, result)
        print(f"\n    ═══ Example {i+1}: {ex.biomarker_status} ═══")
        print(f"    Score: {score:.2f}")
        print(f"    Patient: {ex.patient_context}")
        print(f"    Insight: {result.insight}")

    # Summary
    print(f"\n{'=' * 60}")
    print(f"  Step 8 Complete")
    print(f"  Baseline: {baseline_val:.1f}%  →  Optimized: {optimized_val:.1f}%  ({optimized_val - baseline_val:+.1f}%)")
    print(f"  Saved to: {save_path}")
    print(f"  Next: Step 9 (Eval framework) + Step 10 (E2E test)")
    print(f"{'=' * 60}")

    driver.close()


if __name__ == "__main__":
    main()
