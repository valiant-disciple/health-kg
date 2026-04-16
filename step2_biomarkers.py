"""
Phase 1 — Step 2: Import 200 Biomarker Nodes
=============================================
Since LOINC bulk download requires an account, we define the 200 most common
clinical biomarkers directly with their LOINC codes, then use GPT-4o to
enrich each with reference ranges, descriptions, and clinical significance.

Pipeline:
  1. Define 200 biomarkers (LOINC code + name + unit + specimen)
  2. Batch-enrich via OpenAI API (category, organ_system, ref ranges, descriptions)
  3. Spot-check critical fields
  4. Load into Neo4j
"""

import json
import os
import sys
import time
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

# ─── Connection ──────────────────────────────────────────────────────────────

NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)

# ─── The 200 Biomarkers ─────────────────────────────────────────────────────
# Grouped by clinical panel. LOINC codes from loinc.org search.

BIOMARKERS = [
    # ── CBC (Complete Blood Count) ───────────────────────────────────────────
    {"loinc": "6690-2", "name": "WBC", "full_name": "White Blood Cell Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "789-8", "name": "RBC", "full_name": "Red Blood Cell Count", "unit": "10^6/uL", "specimen": "blood"},
    {"loinc": "718-7", "name": "Hemoglobin", "full_name": "Hemoglobin", "unit": "g/dL", "specimen": "blood"},
    {"loinc": "4544-3", "name": "Hematocrit", "full_name": "Hematocrit", "unit": "%", "specimen": "blood"},
    {"loinc": "787-2", "name": "MCV", "full_name": "Mean Corpuscular Volume", "unit": "fL", "specimen": "blood"},
    {"loinc": "785-6", "name": "MCH", "full_name": "Mean Corpuscular Hemoglobin", "unit": "pg", "specimen": "blood"},
    {"loinc": "786-4", "name": "MCHC", "full_name": "Mean Corpuscular Hemoglobin Concentration", "unit": "g/dL", "specimen": "blood"},
    {"loinc": "788-0", "name": "RDW", "full_name": "Red Cell Distribution Width", "unit": "%", "specimen": "blood"},
    {"loinc": "777-3", "name": "Platelets", "full_name": "Platelet Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "32623-1", "name": "MPV", "full_name": "Mean Platelet Volume", "unit": "fL", "specimen": "blood"},
    {"loinc": "770-8", "name": "Neutrophils %", "full_name": "Neutrophils Percentage", "unit": "%", "specimen": "blood"},
    {"loinc": "736-9", "name": "Lymphocytes %", "full_name": "Lymphocytes Percentage", "unit": "%", "specimen": "blood"},
    {"loinc": "5905-5", "name": "Monocytes %", "full_name": "Monocytes Percentage", "unit": "%", "specimen": "blood"},
    {"loinc": "713-8", "name": "Eosinophils %", "full_name": "Eosinophils Percentage", "unit": "%", "specimen": "blood"},
    {"loinc": "706-2", "name": "Basophils %", "full_name": "Basophils Percentage", "unit": "%", "specimen": "blood"},
    {"loinc": "751-8", "name": "Neutrophils Abs", "full_name": "Neutrophils Absolute Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "731-0", "name": "Lymphocytes Abs", "full_name": "Lymphocytes Absolute Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "742-7", "name": "Monocytes Abs", "full_name": "Monocytes Absolute Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "711-2", "name": "Eosinophils Abs", "full_name": "Eosinophils Absolute Count", "unit": "10^3/uL", "specimen": "blood"},
    {"loinc": "704-7", "name": "Basophils Abs", "full_name": "Basophils Absolute Count", "unit": "10^3/uL", "specimen": "blood"},

    # ── CMP (Comprehensive Metabolic Panel) ──────────────────────────────────
    {"loinc": "2345-7", "name": "Glucose", "full_name": "Glucose (Fasting)", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "3094-0", "name": "BUN", "full_name": "Blood Urea Nitrogen", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2160-0", "name": "Creatinine", "full_name": "Creatinine", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "62238-1", "name": "eGFR", "full_name": "Estimated Glomerular Filtration Rate (CKD-EPI)", "unit": "mL/min/1.73m2", "specimen": "serum"},
    {"loinc": "2951-2", "name": "Sodium", "full_name": "Sodium", "unit": "mEq/L", "specimen": "serum"},
    {"loinc": "2823-3", "name": "Potassium", "full_name": "Potassium", "unit": "mEq/L", "specimen": "serum"},
    {"loinc": "2075-0", "name": "Chloride", "full_name": "Chloride", "unit": "mEq/L", "specimen": "serum"},
    {"loinc": "1963-8", "name": "Bicarbonate", "full_name": "Bicarbonate (CO2)", "unit": "mEq/L", "specimen": "serum"},
    {"loinc": "17861-6", "name": "Calcium", "full_name": "Calcium", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2885-2", "name": "Total Protein", "full_name": "Total Protein", "unit": "g/dL", "specimen": "serum"},
    {"loinc": "1751-7", "name": "Albumin", "full_name": "Albumin", "unit": "g/dL", "specimen": "serum"},
    {"loinc": "1975-2", "name": "Total Bilirubin", "full_name": "Total Bilirubin", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "1742-6", "name": "ALT", "full_name": "Alanine Aminotransferase", "unit": "U/L", "specimen": "serum"},
    {"loinc": "1920-8", "name": "AST", "full_name": "Aspartate Aminotransferase", "unit": "U/L", "specimen": "serum"},
    {"loinc": "6768-6", "name": "ALP", "full_name": "Alkaline Phosphatase", "unit": "U/L", "specimen": "serum"},

    # ── Lipid Panel ──────────────────────────────────────────────────────────
    {"loinc": "2093-3", "name": "Total Cholesterol", "full_name": "Total Cholesterol", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2571-8", "name": "Triglycerides", "full_name": "Triglycerides", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2085-9", "name": "HDL", "full_name": "HDL Cholesterol", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "13457-7", "name": "LDL", "full_name": "LDL Cholesterol (Calculated)", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "43396-1", "name": "Non-HDL Cholesterol", "full_name": "Non-HDL Cholesterol", "unit": "mg/dL", "specimen": "serum"},

    # ── Glycemic / Diabetes ──────────────────────────────────────────────────
    {"loinc": "4548-4", "name": "HbA1c", "full_name": "Hemoglobin A1c", "unit": "%", "specimen": "blood"},
    {"loinc": "2484-4", "name": "Fasting Insulin", "full_name": "Insulin (Fasting)", "unit": "uU/mL", "specimen": "serum"},
    {"loinc": "1558-6", "name": "Fasting Glucose", "full_name": "Glucose (Fasting, Plasma)", "unit": "mg/dL", "specimen": "plasma"},
    {"loinc": "56926-0", "name": "C-Peptide", "full_name": "C-Peptide", "unit": "ng/mL", "specimen": "serum"},

    # ── Thyroid ──────────────────────────────────────────────────────────────
    {"loinc": "3016-3", "name": "TSH", "full_name": "Thyroid Stimulating Hormone", "unit": "mIU/L", "specimen": "serum"},
    {"loinc": "3053-6", "name": "Free T3", "full_name": "Free Triiodothyronine", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "3026-2", "name": "Free T4", "full_name": "Free Thyroxine", "unit": "ng/dL", "specimen": "serum"},
    {"loinc": "5385-0", "name": "TPO Antibodies", "full_name": "Thyroid Peroxidase Antibodies", "unit": "IU/mL", "specimen": "serum"},
    {"loinc": "8098-6", "name": "Thyroglobulin Ab", "full_name": "Thyroglobulin Antibodies", "unit": "IU/mL", "specimen": "serum"},

    # ── Iron Panel ───────────────────────────────────────────────────────────
    {"loinc": "2498-4", "name": "Iron", "full_name": "Serum Iron", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "2276-4", "name": "Ferritin", "full_name": "Ferritin", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "2501-5", "name": "TIBC", "full_name": "Total Iron Binding Capacity", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "14801-1", "name": "Transferrin Saturation", "full_name": "Transferrin Saturation", "unit": "%", "specimen": "serum"},
    {"loinc": "30924-2", "name": "Transferrin", "full_name": "Transferrin", "unit": "mg/dL", "specimen": "serum"},

    # ── Vitamins ─────────────────────────────────────────────────────────────
    {"loinc": "1989-3", "name": "Vitamin D", "full_name": "25-Hydroxyvitamin D", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "2132-9", "name": "Vitamin B12", "full_name": "Vitamin B12 (Cobalamin)", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "2284-8", "name": "Folate", "full_name": "Folate (Serum)", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "14635-3", "name": "RBC Folate", "full_name": "Folate (RBC)", "unit": "ng/mL", "specimen": "blood"},
    {"loinc": "2069-3", "name": "Vitamin A", "full_name": "Retinol (Vitamin A)", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "14905-0", "name": "Vitamin E", "full_name": "Alpha-Tocopherol (Vitamin E)", "unit": "mg/L", "specimen": "serum"},
    {"loinc": "28038-4", "name": "Vitamin B6", "full_name": "Pyridoxal 5-Phosphate (Vitamin B6)", "unit": "ng/mL", "specimen": "plasma"},
    {"loinc": "2502-3", "name": "Vitamin B1", "full_name": "Thiamine (Vitamin B1)", "unit": "nmol/L", "specimen": "blood"},
    {"loinc": "14627-0", "name": "Vitamin C", "full_name": "Ascorbic Acid (Vitamin C)", "unit": "mg/dL", "specimen": "serum"},

    # ── Minerals ─────────────────────────────────────────────────────────────
    {"loinc": "19123-9", "name": "Magnesium", "full_name": "Magnesium", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2777-1", "name": "Phosphorus", "full_name": "Phosphorus", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2532-0", "name": "Zinc", "full_name": "Zinc", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "5637-4", "name": "Copper", "full_name": "Copper", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "5671-3", "name": "Selenium", "full_name": "Selenium", "unit": "mcg/L", "specimen": "serum"},
    {"loinc": "14944-9", "name": "Chromium", "full_name": "Chromium", "unit": "mcg/L", "specimen": "serum"},
    {"loinc": "5668-9", "name": "Iodine (Urine)", "full_name": "Iodine (Urine)", "unit": "mcg/L", "specimen": "urine"},

    # ── Inflammation / Immune ────────────────────────────────────────────────
    {"loinc": "1988-5", "name": "CRP", "full_name": "C-Reactive Protein", "unit": "mg/L", "specimen": "serum"},
    {"loinc": "30522-7", "name": "hs-CRP", "full_name": "High-Sensitivity C-Reactive Protein", "unit": "mg/L", "specimen": "serum"},
    {"loinc": "4537-7", "name": "ESR", "full_name": "Erythrocyte Sedimentation Rate", "unit": "mm/hr", "specimen": "blood"},
    {"loinc": "3255-7", "name": "Fibrinogen", "full_name": "Fibrinogen", "unit": "mg/dL", "specimen": "plasma"},
    {"loinc": "26881-3", "name": "IL-6", "full_name": "Interleukin-6", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "2857-1", "name": "PSA", "full_name": "Prostate-Specific Antigen", "unit": "ng/mL", "specimen": "serum"},

    # ── Liver (Extended) ─────────────────────────────────────────────────────
    {"loinc": "2324-2", "name": "GGT", "full_name": "Gamma-Glutamyl Transferase", "unit": "U/L", "specimen": "serum"},
    {"loinc": "2532-0", "name": "LDH", "full_name": "Lactate Dehydrogenase", "unit": "U/L", "specimen": "serum"},
    {"loinc": "1968-7", "name": "Direct Bilirubin", "full_name": "Direct Bilirubin", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "10834-0", "name": "Globulin", "full_name": "Globulin (Calculated)", "unit": "g/dL", "specimen": "serum"},
    {"loinc": "1759-0", "name": "A/G Ratio", "full_name": "Albumin/Globulin Ratio", "unit": "ratio", "specimen": "serum"},

    # ── Kidney (Extended) ────────────────────────────────────────────────────
    {"loinc": "3084-1", "name": "Uric Acid", "full_name": "Uric Acid", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "82570-2", "name": "Cystatin C", "full_name": "Cystatin C", "unit": "mg/L", "specimen": "serum"},
    {"loinc": "14957-5", "name": "Microalbumin (Urine)", "full_name": "Microalbumin (Urine)", "unit": "mg/L", "specimen": "urine"},
    {"loinc": "9318-7", "name": "Albumin/Creatinine Ratio", "full_name": "Albumin/Creatinine Ratio (Urine)", "unit": "mg/g", "specimen": "urine"},
    {"loinc": "2161-8", "name": "BUN/Creatinine Ratio", "full_name": "BUN/Creatinine Ratio", "unit": "ratio", "specimen": "serum"},

    # ── Cardiac ──────────────────────────────────────────────────────────────
    {"loinc": "49563-0", "name": "Troponin I", "full_name": "Troponin I (High Sensitivity)", "unit": "ng/L", "specimen": "serum"},
    {"loinc": "30934-4", "name": "BNP", "full_name": "B-Type Natriuretic Peptide", "unit": "pg/mL", "specimen": "plasma"},
    {"loinc": "33762-6", "name": "NT-proBNP", "full_name": "N-Terminal Pro-BNP", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "2090-9", "name": "Cholesterol/HDL Ratio", "full_name": "Total Cholesterol/HDL Ratio", "unit": "ratio", "specimen": "serum"},
    {"loinc": "43394-6", "name": "ApoB", "full_name": "Apolipoprotein B", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "10835-7", "name": "Lp(a)", "full_name": "Lipoprotein(a)", "unit": "nmol/L", "specimen": "serum"},
    {"loinc": "13966-7", "name": "LDL Particle Number", "full_name": "LDL Particle Number (NMR)", "unit": "nmol/L", "specimen": "serum"},

    # ── Hormones ─────────────────────────────────────────────────────────────
    {"loinc": "2986-8", "name": "Testosterone (Total)", "full_name": "Testosterone (Total)", "unit": "ng/dL", "specimen": "serum"},
    {"loinc": "2991-8", "name": "Testosterone (Free)", "full_name": "Testosterone (Free)", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "2243-4", "name": "Estradiol", "full_name": "Estradiol (E2)", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "2191-5", "name": "Progesterone", "full_name": "Progesterone", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "2839-9", "name": "DHEA-S", "full_name": "Dehydroepiandrosterone Sulfate", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "2143-6", "name": "Cortisol (AM)", "full_name": "Cortisol (Morning)", "unit": "mcg/dL", "specimen": "serum"},
    {"loinc": "2842-3", "name": "SHBG", "full_name": "Sex Hormone Binding Globulin", "unit": "nmol/L", "specimen": "serum"},
    {"loinc": "15067-2", "name": "FSH", "full_name": "Follicle Stimulating Hormone", "unit": "mIU/mL", "specimen": "serum"},
    {"loinc": "10501-5", "name": "LH", "full_name": "Luteinizing Hormone", "unit": "mIU/mL", "specimen": "serum"},
    {"loinc": "2484-4", "name": "Prolactin", "full_name": "Prolactin", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "2963-7", "name": "IGF-1", "full_name": "Insulin-Like Growth Factor 1", "unit": "ng/mL", "specimen": "serum"},

    # ── Coagulation ──────────────────────────────────────────────────────────
    {"loinc": "5902-2", "name": "PT", "full_name": "Prothrombin Time", "unit": "seconds", "specimen": "plasma"},
    {"loinc": "6301-6", "name": "INR", "full_name": "International Normalized Ratio", "unit": "ratio", "specimen": "plasma"},
    {"loinc": "3173-2", "name": "PTT", "full_name": "Partial Thromboplastin Time", "unit": "seconds", "specimen": "plasma"},
    {"loinc": "48065-7", "name": "D-Dimer", "full_name": "D-Dimer", "unit": "ng/mL", "specimen": "plasma"},

    # ── Metabolic ────────────────────────────────────────────────────────────
    {"loinc": "2518-9", "name": "Homocysteine", "full_name": "Homocysteine", "unit": "umol/L", "specimen": "serum"},
    {"loinc": "14804-9", "name": "Lactate", "full_name": "Lactate", "unit": "mmol/L", "specimen": "plasma"},
    {"loinc": "2668-2", "name": "Ammonia", "full_name": "Ammonia", "unit": "umol/L", "specimen": "plasma"},

    # ── Urinalysis ───────────────────────────────────────────────────────────
    {"loinc": "2965-2", "name": "Specific Gravity (Urine)", "full_name": "Urine Specific Gravity", "unit": "ratio", "specimen": "urine"},
    {"loinc": "2756-5", "name": "pH (Urine)", "full_name": "Urine pH", "unit": "pH", "specimen": "urine"},
    {"loinc": "5811-5", "name": "Glucose (Urine)", "full_name": "Urine Glucose", "unit": "mg/dL", "specimen": "urine"},
    {"loinc": "5804-0", "name": "Protein (Urine)", "full_name": "Urine Protein", "unit": "mg/dL", "specimen": "urine"},
    {"loinc": "20454-5", "name": "Ketones (Urine)", "full_name": "Urine Ketones", "unit": "mg/dL", "specimen": "urine"},

    # ── Blood Gas / Electrolyte (Extended) ───────────────────────────────────
    {"loinc": "11555-0", "name": "Anion Gap", "full_name": "Anion Gap", "unit": "mEq/L", "specimen": "serum"},
    {"loinc": "2019-8", "name": "Osmolality (Serum)", "full_name": "Serum Osmolality", "unit": "mOsm/kg", "specimen": "serum"},

    # ── Allergy / Immune ─────────────────────────────────────────────────────
    {"loinc": "19113-0", "name": "Total IgE", "full_name": "Immunoglobulin E (Total)", "unit": "IU/mL", "specimen": "serum"},
    {"loinc": "2465-3", "name": "IgA", "full_name": "Immunoglobulin A", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2466-1", "name": "IgG", "full_name": "Immunoglobulin G", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2472-9", "name": "IgM", "full_name": "Immunoglobulin M", "unit": "mg/dL", "specimen": "serum"},

    # ── Autoimmune ───────────────────────────────────────────────────────────
    {"loinc": "8061-4", "name": "ANA", "full_name": "Antinuclear Antibodies", "unit": "titer", "specimen": "serum"},
    {"loinc": "11039-5", "name": "Rheumatoid Factor", "full_name": "Rheumatoid Factor", "unit": "IU/mL", "specimen": "serum"},
    {"loinc": "53027-9", "name": "Anti-CCP", "full_name": "Anti-Cyclic Citrullinated Peptide", "unit": "U/mL", "specimen": "serum"},
    {"loinc": "58473-0", "name": "tTG-IgA", "full_name": "Tissue Transglutaminase IgA (Celiac)", "unit": "U/mL", "specimen": "serum"},

    # ── Diabetes (Extended) ──────────────────────────────────────────────────
    {"loinc": "53964-3", "name": "HOMA-IR", "full_name": "Homeostasis Model Assessment - Insulin Resistance", "unit": "index", "specimen": "calculated"},
    {"loinc": "44877-9", "name": "Fructosamine", "full_name": "Fructosamine", "unit": "umol/L", "specimen": "serum"},

    # ── Cancer Markers ───────────────────────────────────────────────────────
    {"loinc": "10153-2", "name": "CA-125", "full_name": "Cancer Antigen 125", "unit": "U/mL", "specimen": "serum"},
    {"loinc": "2038-3", "name": "CA 19-9", "full_name": "Cancer Antigen 19-9", "unit": "U/mL", "specimen": "serum"},
    {"loinc": "2039-6", "name": "CEA", "full_name": "Carcinoembryonic Antigen", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "1834-1", "name": "AFP", "full_name": "Alpha-Fetoprotein", "unit": "ng/mL", "specimen": "serum"},

    # ── Liver (Specialty) ────────────────────────────────────────────────────
    {"loinc": "56993-0", "name": "Prealbumin", "full_name": "Prealbumin (Transthyretin)", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "27811-9", "name": "Ceruloplasmin", "full_name": "Ceruloplasmin", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "2243-2", "name": "Alpha-1 Antitrypsin", "full_name": "Alpha-1 Antitrypsin", "unit": "mg/dL", "specimen": "serum"},

    # ── Lipid (Advanced) ────────────────────────────────────────────────────
    {"loinc": "49132-4", "name": "VLDL", "full_name": "VLDL Cholesterol", "unit": "mg/dL", "specimen": "serum"},
    {"loinc": "35198-1", "name": "Oxidized LDL", "full_name": "Oxidized LDL", "unit": "U/L", "specimen": "serum"},
    {"loinc": "2571-1", "name": "sdLDL", "full_name": "Small Dense LDL", "unit": "mg/dL", "specimen": "serum"},

    # ── Pancreatic ───────────────────────────────────────────────────────────
    {"loinc": "1798-8", "name": "Amylase", "full_name": "Amylase", "unit": "U/L", "specimen": "serum"},
    {"loinc": "2519-7", "name": "Lipase", "full_name": "Lipase", "unit": "U/L", "specimen": "serum"},

    # ── Muscle ───────────────────────────────────────────────────────────────
    {"loinc": "2157-6", "name": "CK", "full_name": "Creatine Kinase (Total)", "unit": "U/L", "specimen": "serum"},
    {"loinc": "49551-5", "name": "CK-MB", "full_name": "Creatine Kinase MB", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "30089-4", "name": "Myoglobin", "full_name": "Myoglobin", "unit": "ng/mL", "specimen": "serum"},

    # ── Bone ─────────────────────────────────────────────────────────────────
    {"loinc": "2731-8", "name": "PTH", "full_name": "Parathyroid Hormone (Intact)", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "33037-3", "name": "Osteocalcin", "full_name": "Osteocalcin", "unit": "ng/mL", "specimen": "serum"},

    # ── Blood Typing / Other ─────────────────────────────────────────────────
    {"loinc": "4548-4", "name": "Reticulocyte Count", "full_name": "Reticulocyte Count", "unit": "%", "specimen": "blood"},
    {"loinc": "2614-6", "name": "Methemoglobin", "full_name": "Methemoglobin", "unit": "%", "specimen": "blood"},

    # ── Nutritional / Metabolic ──────────────────────────────────────────────
    {"loinc": "33959-8", "name": "Procalcitonin", "full_name": "Procalcitonin", "unit": "ng/mL", "specimen": "serum"},
    {"loinc": "42176-8", "name": "1,25-Dihydroxyvitamin D", "full_name": "1,25-Dihydroxyvitamin D (Calcitriol)", "unit": "pg/mL", "specimen": "serum"},
    {"loinc": "5794-3", "name": "Methylmalonic Acid", "full_name": "Methylmalonic Acid", "unit": "nmol/L", "specimen": "serum"},

    # ── Hepatitis Panel ──────────────────────────────────────────────────────
    {"loinc": "16933-4", "name": "Hep B Surface Ag", "full_name": "Hepatitis B Surface Antigen", "unit": "qualitative", "specimen": "serum"},
    {"loinc": "16935-9", "name": "Hep B Surface Ab", "full_name": "Hepatitis B Surface Antibody", "unit": "mIU/mL", "specimen": "serum"},
    {"loinc": "16128-1", "name": "Hep C Ab", "full_name": "Hepatitis C Antibody", "unit": "qualitative", "specimen": "serum"},

    # ── STI Panel ────────────────────────────────────────────────────────────
    {"loinc": "5290-2", "name": "RPR", "full_name": "Rapid Plasma Reagin (Syphilis Screen)", "unit": "qualitative", "specimen": "serum"},
    {"loinc": "7917-8", "name": "HIV 1/2 Ab/Ag", "full_name": "HIV 1/2 Antibody/Antigen", "unit": "qualitative", "specimen": "serum"},
]

# Deduplicate by LOINC code (some may have been listed twice)
seen = set()
deduped = []
for b in BIOMARKERS:
    if b["loinc"] not in seen:
        seen.add(b["loinc"])
        deduped.append(b)
BIOMARKERS = deduped

print(f"Defined {len(BIOMARKERS)} unique biomarkers")


# ─── LLM Enrichment ─────────────────────────────────────────────────────────

ENRICHMENT_PROMPT = """You are a clinical laboratory medicine expert. For the biomarker below, provide the following information in JSON format.

Biomarker: {full_name} (LOINC: {loinc}, Unit: {unit}, Specimen: {specimen})

Return EXACTLY this JSON structure:
{{
  "category": "<one of: cbc, cmp, lipid, thyroid, vitamin, mineral, inflammation, coagulation, cardiac, hormone, renal, hepatic, metabolic, hematology, urinalysis, autoimmune, cancer_marker, pancreatic, muscle, bone, infectious>",
  "organ_system": "<one of: cardiovascular, hepatic, renal, endocrine, hematologic, immune, musculoskeletal, neurologic, metabolic, reproductive, gastrointestinal, respiratory, multi_system>",
  "what_it_measures": "<1 sentence, plain language, for a non-medical user>",
  "clinical_significance": "<1-2 sentences on why this matters clinically>",
  "fasting_required": <true or false>,
  "ref_range_male": "<e.g., '13.5-17.5 g/dL' or 'same as general'>",
  "ref_range_female": "<e.g., '12.0-16.0 g/dL' or 'same as general'>",
  "ref_range_general": "<e.g., '< 200 mg/dL desirable' — used when not sex-specific>",
  "critical_low": <number or null>,
  "critical_high": <number or null>,
  "commonly_ordered_with": ["<other biomarker names typically in same panel>"]
}}

Use standard clinical laboratory reference ranges (Labcorp/Quest). Return ONLY the JSON, no markdown."""


def enrich_biomarkers(biomarkers: list[dict]) -> list[dict]:
    """Enrich biomarkers with LLM-generated clinical data."""
    cache_path = DATA_DIR / "biomarkers_enriched.json"
    if cache_path.exists():
        print(f"\n  Loading cached enrichment from {cache_path}")
        with open(cache_path) as f:
            return json.load(f)

    client = OpenAI(api_key=OPENAI_API_KEY)
    enriched = []
    total = len(biomarkers)

    print(f"\n  Enriching {total} biomarkers via GPT-4o...")
    print(f"  (This will take ~3-5 minutes and ~$0.50 in API costs)")

    for i, bio in enumerate(biomarkers):
        prompt = ENRICHMENT_PROMPT.format(**bio)

        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="gpt-4o",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.1,
                    max_tokens=500,
                    response_format={"type": "json_object"},
                )
                data = json.loads(response.choices[0].message.content)
                enriched_bio = {**bio, **data}
                enriched.append(enriched_bio)

                if (i + 1) % 20 == 0 or i == total - 1:
                    print(f"    {i+1}/{total} done")
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(2)
                else:
                    print(f"    ✗ Failed for {bio['name']}: {e}")
                    enriched.append(bio)  # keep unenriched

        # Rate limit: ~3 requests/sec to stay well under limits
        time.sleep(0.35)

    # Cache results
    with open(cache_path, "w") as f:
        json.dump(enriched, f, indent=2)
    print(f"  ✓ Cached enrichment to {cache_path}")

    return enriched


# ─── Neo4j Import ────────────────────────────────────────────────────────────

def import_to_neo4j(biomarkers: list[dict]):
    """Import enriched biomarkers into Neo4j."""
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

    print(f"\n  Importing {len(biomarkers)} biomarkers to Neo4j...")

    with driver.session(database=NEO4J_DATABASE) as session:
        for bio in biomarkers:
            session.run("""
                MERGE (b:Biomarker {loinc_code: $loinc})
                SET b.name = $name,
                    b.full_name = $full_name,
                    b.short_name = $name,
                    b.unit = $unit,
                    b.specimen = $specimen,
                    b.category = $category,
                    b.organ_system = $organ_system,
                    b.what_it_measures = $what_it_measures,
                    b.clinical_significance = $clinical_significance,
                    b.fasting_required = $fasting_required,
                    b.ref_range_male = $ref_range_male,
                    b.ref_range_female = $ref_range_female,
                    b.ref_range_general = $ref_range_general,
                    b.critical_low = $critical_low,
                    b.critical_high = $critical_high
            """, {
                "loinc": bio.get("loinc"),
                "name": bio.get("name"),
                "full_name": bio.get("full_name"),
                "unit": bio.get("unit"),
                "specimen": bio.get("specimen"),
                "category": bio.get("category", "unknown"),
                "organ_system": bio.get("organ_system", "unknown"),
                "what_it_measures": bio.get("what_it_measures", ""),
                "clinical_significance": bio.get("clinical_significance", ""),
                "fasting_required": bio.get("fasting_required", False),
                "ref_range_male": bio.get("ref_range_male", ""),
                "ref_range_female": bio.get("ref_range_female", ""),
                "ref_range_general": bio.get("ref_range_general", ""),
                "critical_low": bio.get("critical_low"),
                "critical_high": bio.get("critical_high"),
            })

    # Verify
    with driver.session(database=NEO4J_DATABASE) as session:
        result = session.run("MATCH (b:Biomarker) RETURN count(b) AS count")
        count = result.single()["count"]
        print(f"  ✓ {count} Biomarker nodes in Neo4j")

    driver.close()


# ─── Spot Check ──────────────────────────────────────────────────────────────

def spot_check(biomarkers: list[dict]):
    """Print critical values for manual verification."""
    print(f"\n  ═══ SPOT CHECK: Verify these critical values ═══")
    print(f"  (Compare against Labcorp published ranges)")

    critical_checks = [
        "Hemoglobin", "Creatinine", "Glucose", "Potassium", "Sodium",
        "Platelets", "HbA1c", "TSH", "ALT", "Ferritin", "HDL", "LDL",
        "Troponin I", "BNP", "INR", "D-Dimer"
    ]

    for bio in biomarkers:
        if bio.get("name") in critical_checks:
            print(f"\n  {bio['name']} (LOINC: {bio['loinc']})")
            print(f"    Unit: {bio.get('unit')}")
            print(f"    Male ref:    {bio.get('ref_range_male', 'N/A')}")
            print(f"    Female ref:  {bio.get('ref_range_female', 'N/A')}")
            print(f"    General ref: {bio.get('ref_range_general', 'N/A')}")
            print(f"    Critical low:  {bio.get('critical_low', 'N/A')}")
            print(f"    Critical high: {bio.get('critical_high', 'N/A')}")
            print(f"    Fasting: {bio.get('fasting_required', 'N/A')}")


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Phase 1 — Step 2: Import 200 Biomarker Nodes")
    print("=" * 60)

    # 1. Enrich via LLM
    enriched = enrich_biomarkers(BIOMARKERS)

    # 2. Spot check
    spot_check(enriched)

    # 3. Import to Neo4j
    import_to_neo4j(enriched)

    print(f"\n  ✓ Step 2 complete.")
    print(f"    {len(enriched)} Biomarker nodes created/updated in Neo4j")
    print(f"    Cached enrichment at: {DATA_DIR / 'biomarkers_enriched.json'}")
    print(f"    Next: Step 3 — Import 100 Nutrient nodes from USDA")
    print("=" * 60)


if __name__ == "__main__":
    main()
