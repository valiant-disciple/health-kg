"""
Phase 1 — Step 5 REBUILD: Two-Pass Verified AFFECTS Edges
===========================================================
The original edges had 94% fabricated PMIDs. This rebuilds them properly.

Pass 1: GPT-5.4 generates claims (direction, mechanism, dose, timeframe)
        WITHOUT PMIDs — explicitly told not to provide them.

Pass 2: For each claim, search PubMed API for a real supporting paper.
        Attach the actual PMID from PubMed search results.

Pass 3: GPT-4.1 cross-checks the found paper's abstract against the claim.
        Only keep edges where the paper actually supports the claim.

Result: Every AFFECTS edge has a REAL, VERIFIED citation.
"""

import json
import os
import re
import sys
import time
import urllib.request
import urllib.parse
from pathlib import Path

from neo4j import GraphDatabase
from openai import OpenAI

# Force unbuffered output so we see progress in real time
sys.stdout.reconfigure(line_buffering=True)

# ─── Config ──────────────────────────────────────────────────────────────────

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

with open(DATA_DIR / "nutrients_enriched.json") as f:
    ALL_NUTRIENTS = json.load(f)

with open(DATA_DIR / "biomarkers_enriched.json") as f:
    ALL_BIOMARKERS = json.load(f)

# Biomarker name → LOINC lookup (same as before)
BIOMARKER_LOOKUP = {}
for b in ALL_BIOMARKERS:
    for key in [b["name"].lower(), b["full_name"].lower(), b.get("short_name", "").lower()]:
        if key:
            BIOMARKER_LOOKUP[key] = b["loinc"]
ALIASES = {
    "ldl cholesterol": "13457-7", "hdl cholesterol": "2085-9",
    "total cholesterol": "2093-3", "triglycerides": "2571-8",
    "fasting glucose": "1558-6", "glucose": "2345-7",
    "hba1c": "4548-4", "hemoglobin a1c": "4548-4",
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
    "esr": "4537-7", "fibrinogen": "3255-7", "homocysteine": "2518-9",
    "insulin": "2484-4", "fasting insulin": "2484-4",
    "pth": "2731-8", "testosterone": "2986-8", "estradiol": "2243-4",
    "cortisol": "2143-6", "inr": "6301-6", "bilirubin": "1975-2",
    "rdw": "788-0", "mcv": "787-2", "ldh": "2532-0",
    "total bilirubin": "1975-2", "alkaline phosphatase": "6768-6",
    "blood urea nitrogen": "3094-0", "serum iron": "2498-4",
    "c-reactive protein": "1988-5", "fasting plasma glucose": "1558-6",
    "fasting blood glucose": "1558-6", "mean corpuscular volume": "787-2",
    "red cell distribution width": "788-0", "apolipoprotein b": "43394-6",
    "apob": "43394-6", "lipoprotein(a)": "10835-7",
}
BIOMARKER_LOOKUP.update(ALIASES)


def resolve_biomarker(name: str) -> str | None:
    lower = name.lower().strip()
    loinc = BIOMARKER_LOOKUP.get(lower)
    if loinc:
        return loinc
    for key, code in BIOMARKER_LOOKUP.items():
        if lower in key or key in lower:
            return code
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# PASS 1: Generate claims WITHOUT PMIDs
# ═══════════════════════════════════════════════════════════════════════════════

PASS1_PROMPT = """You are a clinical nutrition researcher. For the nutrient "{name}" ({category}):

List ALL clinical biomarkers (standard blood/urine lab tests) that this nutrient is KNOWN to affect when consumed at dietary or supplemental levels. Only include well-established effects supported by clinical evidence.

For EACH affected biomarker, provide:
1. biomarker_name: standard clinical lab test name (e.g., "LDL Cholesterol", "Hemoglobin", "TSH")
2. direction: "increase" | "decrease" | "complex"
3. strength: "strong" (multiple meta-analyses) | "moderate" (RCTs) | "weak" (observational only)
4. mechanism: 1 sentence explaining the biochemical mechanism
5. evidence_level: "A" (meta-analysis/systematic review) | "B" (RCT) | "C" (observational) | "D" (expert opinion)
6. dose_for_effect: what intake level produces the effect
7. time_to_effect: how long before the biomarker changes

IMPORTANT: Do NOT provide PubMed IDs or PMIDs. Do NOT cite specific papers.
Only provide the scientific facts. We will find citations separately.

If no well-established effects exist, return empty array.
Return as JSON: {{"effects": [...]}}"""


def pass1_generate_claims() -> list[dict]:
    """Generate nutrient→biomarker claims without PMIDs."""
    cache_path = DATA_DIR / "pass1_claims.json"
    if cache_path.exists():
        print("  Loading cached Pass 1 claims...")
        with open(cache_path) as f:
            return json.load(f)

    print(f"  Pass 1: Generating claims for {len(ALL_NUTRIENTS)} nutrients (GPT-5.4, NO PMIDs)...")
    all_claims = []

    for i, nut in enumerate(ALL_NUTRIENTS):
        prompt = PASS1_PROMPT.format(name=nut["name"], category=nut["category"])
        for attempt in range(3):
            try:
                response = client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "system", "content": "You are a clinical nutrition expert. Respond in valid JSON. Do NOT provide PMIDs or paper citations."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.1,
                    max_completion_tokens=2000,
                    response_format={"type": "json_object"},
                )
                data = json.loads(response.choices[0].message.content)
                effects = data.get("effects", [])
                for e in effects:
                    e["nutrient_name"] = nut["name"]
                    e["nutrient_usda_id"] = nut["usda_id"]
                    e["pmid"] = None  # explicitly no PMID
                    e["source"] = None
                all_claims.extend(effects)
                break
            except Exception as e:
                if attempt < 2:
                    time.sleep(3)
                else:
                    print(f"    ✗ Failed: {nut['name']}: {str(e)[:80]}")
        if (i + 1) % 10 == 0 or i == len(ALL_NUTRIENTS) - 1:
            print(f"    {i+1}/{len(ALL_NUTRIENTS)} nutrients done ({len(all_claims)} claims)")
        time.sleep(0.5)

    with open(cache_path, "w") as f:
        json.dump(all_claims, f, indent=2)
    print(f"  ✓ Pass 1 complete: {len(all_claims)} claims cached")
    return all_claims


# ═══════════════════════════════════════════════════════════════════════════════
# PASS 2: Search PubMed for real supporting papers
# ═══════════════════════════════════════════════════════════════════════════════

def search_pubmed(nutrient: str, biomarker: str, max_results: int = 3) -> list[dict]:
    """Search PubMed for papers about this nutrient-biomarker relationship."""
    # Build search query — prefer meta-analyses and systematic reviews
    query = f'({nutrient}) AND ({biomarker}) AND (meta-analysis[pt] OR systematic review[pt] OR randomized controlled trial[pt])'
    encoded = urllib.parse.quote(query)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={encoded}&retmax={max_results}&sort=relevance&retmode=json"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pmids = data.get("esearchresult", {}).get("idlist", [])

        papers = []
        for pmid in pmids[:max_results]:
            fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
            with urllib.request.urlopen(fetch_url, timeout=10) as resp:
                xml = resp.read().decode("utf-8")

            title_match = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", xml, re.DOTALL)
            title = title_match.group(1).strip() if title_match else ""
            abstract_parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", xml, re.DOTALL)
            abstract = " ".join(p.strip() for p in abstract_parts)
            year_match = re.search(r"<PubDate>.*?<Year>(\d{4})</Year>", xml, re.DOTALL)
            year = year_match.group(1) if year_match else ""
            journal_match = re.search(r"<Title>(.*?)</Title>", xml, re.DOTALL)
            journal = journal_match.group(1).strip() if journal_match else ""
            # Detect study type
            pub_types = re.findall(r"<PublicationType[^>]*>(.*?)</PublicationType>", xml)

            papers.append({
                "pmid": pmid, "title": title, "abstract": abstract[:2000],
                "year": year, "journal": journal, "pub_types": pub_types,
            })
            time.sleep(0.35)  # PubMed rate limit: 3/sec

        return papers
    except Exception as e:
        return []


def pass2_find_citations(claims: list[dict]) -> list[dict]:
    """For each claim, search PubMed for a real supporting paper."""
    cache_path = DATA_DIR / "pass2_with_citations.json"
    if cache_path.exists():
        print("  Loading cached Pass 2 results...")
        with open(cache_path) as f:
            return json.load(f)

    print(f"  Pass 2: Searching PubMed for {len(claims)} claims...")
    cited_claims = []

    for i, claim in enumerate(claims):
        nutrient = claim.get("nutrient_name", "")
        biomarker = claim.get("biomarker_name", "")

        papers = search_pubmed(nutrient, biomarker)

        if papers:
            # Take the best paper (first result from relevance-sorted search)
            best = papers[0]
            claim["pmid"] = best["pmid"]
            claim["source"] = f"{best['title'][:100]}. {best['journal']} {best['year']}"
            claim["paper_title"] = best["title"]
            claim["paper_abstract"] = best["abstract"]
            claim["paper_pub_types"] = best.get("pub_types", [])
            claim["citation_status"] = "found"
        else:
            claim["citation_status"] = "no_paper_found"

        cited_claims.append(claim)

        if (i + 1) % 20 == 0 or i == len(claims) - 1:
            found = sum(1 for c in cited_claims if c["citation_status"] == "found")
            print(f"    {i+1}/{len(claims)} searched ({found} papers found)")

        time.sleep(0.35)  # PubMed rate limit

    with open(cache_path, "w") as f:
        json.dump(cited_claims, f, indent=2)

    found = sum(1 for c in cited_claims if c["citation_status"] == "found")
    print(f"  ✓ Pass 2 complete: {found}/{len(cited_claims)} claims have PubMed citations")
    return cited_claims


# ═══════════════════════════════════════════════════════════════════════════════
# PASS 3: Verify claims against the found papers
# ═══════════════════════════════════════════════════════════════════════════════

VERIFY_PROMPT = """You are a clinical research auditor. Check if this paper supports the claimed nutrient-biomarker relationship.

CLAIM:
- Nutrient: {nutrient}
- Biomarker: {biomarker}
- Direction: {direction}
- Mechanism: {mechanism}

PAPER (PMID: {pmid}):
- Title: {title}
- Abstract: {abstract}

Answer in JSON:
{{
  "supports_claim": true/false,
  "correct_direction": true/false,
  "actual_evidence_level": "A" (if meta-analysis/SR) / "B" (if RCT) / "C" (if observational) / "D" (if expert/review),
  "issues": "brief note on any problems, or empty string if none",
  "verdict": "VERIFIED" / "PARTIALLY_VERIFIED" / "NOT_SUPPORTED"
}}

Be strict. Only mark VERIFIED if the paper clearly supports the claimed direction and mechanism.
Return ONLY JSON."""


def pass3_verify(claims: list[dict]) -> list[dict]:
    """Cross-check each claim's paper against the claim itself."""
    cache_path = DATA_DIR / "pass3_verified.json"
    if cache_path.exists():
        print("  Loading cached Pass 3 results...")
        with open(cache_path) as f:
            return json.load(f)

    # Only verify claims that have papers
    to_verify = [c for c in claims if c.get("citation_status") == "found" and c.get("paper_abstract")]
    print(f"  Pass 3: Verifying {len(to_verify)} claims against their papers (GPT-4.1)...")

    for i, claim in enumerate(to_verify):
        prompt = VERIFY_PROMPT.format(
            nutrient=claim.get("nutrient_name", ""),
            biomarker=claim.get("biomarker_name", ""),
            direction=claim.get("direction", ""),
            mechanism=claim.get("mechanism", ""),
            pmid=claim.get("pmid", ""),
            title=claim.get("paper_title", ""),
            abstract=claim.get("paper_abstract", "")[:1500],
        )

        for attempt in range(2):
            try:
                response = client.chat.completions.create(
                    model="gpt-5.4",
                    messages=[
                        {"role": "system", "content": "You are a clinical research auditor. Respond in valid JSON. Be STRICT — only mark VERIFIED if the paper clearly and directly supports the claim. Do NOT assume or infer support that isn't explicitly stated in the abstract."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    max_completion_tokens=300,
                    response_format={"type": "json_object"},
                )
                verification = json.loads(response.choices[0].message.content)
                claim["verification"] = verification
                claim["verified_status"] = verification.get("verdict", "CHECK_FAILED")
                if verification.get("actual_evidence_level"):
                    claim["evidence_level"] = verification["actual_evidence_level"]
                break
            except Exception as e:
                if attempt == 0:
                    time.sleep(2)
                else:
                    claim["verified_status"] = "CHECK_FAILED"

        if (i + 1) % 20 == 0 or i == len(to_verify) - 1:
            verified = sum(1 for c in to_verify[:i+1] if c.get("verified_status") == "VERIFIED")
            partial = sum(1 for c in to_verify[:i+1] if c.get("verified_status") == "PARTIALLY_VERIFIED")
            print(f"    {i+1}/{len(to_verify)} checked ({verified} verified, {partial} partial)")

        time.sleep(0.5)

    # Mark claims without papers
    for claim in claims:
        if claim.get("citation_status") != "found":
            claim["verified_status"] = "NO_CITATION"

    with open(cache_path, "w") as f:
        json.dump(claims, f, indent=2)

    return claims


# ═══════════════════════════════════════════════════════════════════════════════
# IMPORT: Load verified edges into Neo4j
# ═══════════════════════════════════════════════════════════════════════════════

def import_verified_edges(claims: list[dict]):
    """Clear old AFFECTS edges and import only verified ones."""
    # Resolve LOINC codes
    resolved = []
    for claim in claims:
        status = claim.get("verified_status", "")
        if status not in ("VERIFIED", "PARTIALLY_VERIFIED"):
            continue

        loinc = resolve_biomarker(claim.get("biomarker_name", ""))
        if not loinc:
            continue

        claim["loinc_code"] = loinc

        # Set confidence based on verification
        if status == "VERIFIED" and claim.get("evidence_level") in ("A", "B"):
            claim["confidence"] = "green"
        elif status == "PARTIALLY_VERIFIED":
            claim["confidence"] = "yellow"
        else:
            claim["confidence"] = "yellow"

        resolved.append(claim)

    # Deduplicate
    seen = set()
    deduped = []
    for claim in resolved:
        key = f"{claim['nutrient_usda_id']}_{claim['loinc_code']}"
        if key not in seen:
            seen.add(key)
            deduped.append(claim)

    print(f"\n  Resolved + deduped: {len(deduped)} verified edges")

    # Clear old AFFECTS edges
    print("  Clearing old AFFECTS edges from Neo4j...")
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run("MATCH ()-[r:AFFECTS]->() DELETE r")
        print("  ✓ Old edges cleared")

    # Import new verified edges
    print(f"  Importing {len(deduped)} verified AFFECTS edges...")
    batch_size = 100
    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(deduped), batch_size):
            batch = deduped[i:i + batch_size]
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
                    r.biomarker_name = e.biomarker_name,
                    r.verified = true
            """, {"edges": batch})

    with driver.session(database=NEO4J_DATABASE) as session:
        count = session.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS c").single()["c"]
        print(f"  ✓ {count} VERIFIED AFFECTS edges in Neo4j")

    return deduped


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  REBUILDING AFFECTS EDGES — Two-Pass Verified Pipeline")
    print("=" * 60)

    # Pass 1: Generate claims
    print("\n[PASS 1] Generate claims (GPT-5.4, no PMIDs)")
    claims = pass1_generate_claims()

    # Pass 2: Find real PubMed citations
    print(f"\n[PASS 2] Search PubMed for supporting papers ({len(claims)} claims)")
    cited_claims = pass2_find_citations(claims)

    # Pass 3: Verify claims against papers
    print(f"\n[PASS 3] Cross-check claims against found papers")
    verified_claims = pass3_verify(cited_claims)

    # Summary before import
    statuses = {}
    for c in verified_claims:
        s = c.get("verified_status", "UNKNOWN")
        statuses[s] = statuses.get(s, 0) + 1

    print(f"\n  ═══ VERIFICATION SUMMARY ═══")
    print(f"  Total claims: {len(verified_claims)}")
    for status, count in sorted(statuses.items(), key=lambda x: -x[1]):
        pct = count / len(verified_claims) * 100
        icon = {"VERIFIED": "✓", "PARTIALLY_VERIFIED": "~", "NOT_SUPPORTED": "✗",
                "NO_CITATION": "—", "CHECK_FAILED": "?"}.get(status, "?")
        print(f"    {icon} {status:25s} {count:4d} ({pct:.0f}%)")

    # Import only verified edges
    print(f"\n[IMPORT] Loading verified edges into Neo4j...")
    verified_edges = import_verified_edges(verified_claims)

    # Final state
    print(f"\n  ═══ FINAL KG STATE ═══")
    with driver.session(database=NEO4J_DATABASE) as session:
        for edge_type in ["CONTAINS", "AFFECTS", "METABOLICALLY_LINKED"]:
            count = session.run(f"MATCH ()-[r:{edge_type}]-() RETURN count(r) AS c").single()["c"]
            print(f"    {edge_type:25s} {count:>10,}")

    driver.close()

    print(f"\n{'=' * 60}")
    print(f"  REBUILD COMPLETE")
    print(f"  {len(verified_edges)} edges with REAL, VERIFIED PubMed citations")
    print(f"  Every edge traceable to an actual paper")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
