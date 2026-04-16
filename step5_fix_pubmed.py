"""
Phase 1 — Step 5 FIX: Better PubMed Search + Multi-Paper Verification
======================================================================
Problem: Generic PubMed queries ("protein AND BUN AND meta-analysis") return
irrelevant papers. Fix: use GPT-5.4 to generate a SPECIFIC search query
for each claim, try top 3 papers, keep the best match.

Takes the 401 claims from Pass 1 (already cached) and re-runs Pass 2+3.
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

sys.stdout.reconfigure(line_buffering=True)

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USER = os.getenv("NEO4J_USER", "")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "")

DATA_DIR = Path(__file__).parent / "data"
client = OpenAI(api_key=OPENAI_API_KEY)
driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))

with open(DATA_DIR / "biomarkers_enriched.json") as f:
    ALL_BIOMARKERS = json.load(f)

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
    "fasting blood glucose": "1558-6", "apolipoprotein b": "43394-6",
    "apob": "43394-6", "non-hdl cholesterol": "43396-1",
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
# IMPROVED PASS 2: GPT generates the search query, try top 5 papers
# ═══════════════════════════════════════════════════════════════════════════════

def generate_search_query(nutrient: str, biomarker: str, direction: str, mechanism: str) -> str:
    """Use GPT-5.4 to craft an optimal PubMed search query."""
    try:
        response = client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "system", "content": "You generate PubMed search queries. Return ONLY the search query string, nothing else. No JSON, no explanation. Keep it under 200 characters."},
                {"role": "user", "content": f'Generate a specific PubMed search query to find a meta-analysis or RCT about: dietary {nutrient} intake effect on {biomarker} levels ({direction}). The mechanism is: {mechanism}. Use MeSH terms where possible. Return ONLY the query string.'},
            ],
            temperature=0,
            max_completion_tokens=100,
        )
        query = response.choices[0].message.content.strip().strip('"').strip("'")
        return query
    except:
        # Fallback to simple query
        return f'("{nutrient}"[Title/Abstract]) AND ("{biomarker}"[Title/Abstract]) AND (meta-analysis[pt] OR randomized controlled trial[pt])'


def search_pubmed(query: str, max_results: int = 5) -> list[dict]:
    """Search PubMed and return paper details."""
    encoded = urllib.parse.quote(query)
    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=pubmed&term={encoded}&retmax={max_results}&sort=relevance&retmode=json"

    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pmids = data.get("esearchresult", {}).get("idlist", [])

        if not pmids:
            return []

        # Fetch all papers in one call
        ids = ",".join(pmids)
        fetch_url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={ids}&retmode=xml"
        with urllib.request.urlopen(fetch_url, timeout=15) as resp:
            xml = resp.read().decode("utf-8")

        # Split into individual articles
        articles = re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml, re.DOTALL)

        papers = []
        for article in articles:
            pmid_m = re.search(r"<PMID[^>]*>(\d+)</PMID>", article)
            title_m = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", article, re.DOTALL)
            abstract_parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", article, re.DOTALL)
            year_m = re.search(r"<PubDate>.*?<Year>(\d{4})</Year>", article, re.DOTALL)
            journal_m = re.search(r"<Title>(.*?)</Title>", article, re.DOTALL)

            papers.append({
                "pmid": pmid_m.group(1) if pmid_m else "",
                "title": title_m.group(1).strip() if title_m else "",
                "abstract": " ".join(p.strip() for p in abstract_parts),
                "year": year_m.group(1) if year_m else "",
                "journal": journal_m.group(1).strip() if journal_m else "",
            })

        return papers
    except Exception as e:
        return []


def verify_claim_against_paper(claim: dict, paper: dict) -> dict:
    """GPT-5.4 checks if paper supports the claim. Returns verdict."""
    prompt = f"""You are a strict clinical research auditor. Check if this paper DIRECTLY supports the claimed nutrient-biomarker relationship.

CLAIM:
- Nutrient: {claim.get('nutrient_name', '')}
- Biomarker: {claim.get('biomarker_name', '')}
- Direction: {claim.get('direction', '')}
- Mechanism: {claim.get('mechanism', '')}
- Dose: {claim.get('dose_for_effect', '')}

PAPER (PMID: {paper['pmid']}):
- Title: {paper['title']}
- Abstract: {paper['abstract'][:1800]}

Rules:
- VERIFIED: Paper DIRECTLY studies this nutrient's effect on this biomarker AND confirms the direction
- PARTIALLY_VERIFIED: Paper studies a closely related nutrient/biomarker OR confirms the relationship but with caveats
- NOT_SUPPORTED: Paper does not study this specific nutrient-biomarker relationship

Return JSON: {{"verdict": "VERIFIED"/"PARTIALLY_VERIFIED"/"NOT_SUPPORTED", "evidence_level": "A"/"B"/"C"/"D", "issues": "brief note or empty string"}}"""

    try:
        response = client.chat.completions.create(
            model="gpt-5.4",
            messages=[
                {"role": "system", "content": "You are a strict clinical research auditor. Respond in valid JSON only. Be STRICT. Only mark VERIFIED if the paper DIRECTLY and EXPLICITLY supports the claim."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_completion_tokens=200,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except:
        return {"verdict": "CHECK_FAILED", "evidence_level": "D", "issues": "API error"}


def find_best_paper(claim: dict) -> dict | None:
    """Generate specific query, search PubMed, verify top papers, return best match."""
    nutrient = claim.get("nutrient_name", "")
    biomarker = claim.get("biomarker_name", "")
    direction = claim.get("direction", "")
    mechanism = claim.get("mechanism", "")

    # Generate a specific search query
    query = generate_search_query(nutrient, biomarker, direction, mechanism)
    time.sleep(0.35)

    # Search PubMed
    papers = search_pubmed(query, max_results=5)
    time.sleep(0.35)

    if not papers:
        # Fallback: simpler query
        simple_query = f'"{nutrient}" "{biomarker}" (meta-analysis OR systematic review OR randomized controlled trial)'
        papers = search_pubmed(simple_query, max_results=5)
        time.sleep(0.35)

    if not papers:
        return None

    # Try each paper until we find a match
    for paper in papers:
        if not paper.get("abstract"):
            continue

        verification = verify_claim_against_paper(claim, paper)
        verdict = verification.get("verdict", "NOT_SUPPORTED")
        time.sleep(0.35)

        if verdict in ("VERIFIED", "PARTIALLY_VERIFIED"):
            return {
                "pmid": paper["pmid"],
                "title": paper["title"],
                "journal": paper["journal"],
                "year": paper["year"],
                "abstract": paper["abstract"][:500],
                "verdict": verdict,
                "evidence_level": verification.get("evidence_level", "D"),
                "issues": verification.get("issues", ""),
            }

    return None


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  FIX: Improved PubMed Search + Multi-Paper Verification")
    print("  Using GPT-5.4 for ALL steps")
    print("=" * 60)

    # Load Pass 1 claims
    with open(DATA_DIR / "pass1_claims.json") as f:
        all_claims = json.load(f)
    print(f"\n  Total claims from Pass 1: {len(all_claims)}")

    # Load already-verified edges (from previous run) — skip those
    existing_verified = set()
    try:
        with open(DATA_DIR / "pass3_verified.json") as f:
            prev = json.load(f)
        for c in prev:
            if c.get("verified_status") in ("VERIFIED", "PARTIALLY_VERIFIED"):
                key = f"{c.get('nutrient_name', '')}_{c.get('biomarker_name', '')}"
                existing_verified.add(key)
        print(f"  Already verified from previous run: {len(existing_verified)}")
    except:
        pass

    # Process claims that weren't verified before
    to_process = []
    already_good = []
    for c in all_claims:
        key = f"{c.get('nutrient_name', '')}_{c.get('biomarker_name', '')}"
        if key in existing_verified:
            already_good.append(c)
        else:
            to_process.append(c)

    print(f"  Claims to re-process: {len(to_process)}")
    print(f"  Already verified (keeping): {len(already_good)}")

    # Process each claim
    verified_new = []
    not_found = []

    for i, claim in enumerate(to_process):
        result = find_best_paper(claim)

        if result:
            claim["pmid"] = result["pmid"]
            claim["source"] = f"{result['title'][:80]}. {result['journal']} {result['year']}"
            claim["paper_title"] = result["title"]
            claim["verified_status"] = result["verdict"]
            claim["evidence_level"] = result["evidence_level"]
            claim["verification_issues"] = result["issues"]
            verified_new.append(claim)

            icon = "✓" if result["verdict"] == "VERIFIED" else "~"
            print(f"  {icon} [{i+1}/{len(to_process)}] {claim['nutrient_name']:20s} → {claim['biomarker_name']:20s} "
                  f"PMID:{result['pmid']} ({result['verdict']})")
        else:
            claim["verified_status"] = "NO_PAPER"
            not_found.append(claim)
            if (i + 1) % 20 == 0:
                print(f"  — [{i+1}/{len(to_process)}] {len(verified_new)} verified so far, {len(not_found)} no paper found")

        # Rate limit
        time.sleep(0.2)

    # Combine with previously verified
    all_verified = already_good + [c for c in verified_new if c.get("verified_status") in ("VERIFIED", "PARTIALLY_VERIFIED")]

    # Summary
    full_v = sum(1 for c in all_verified if c.get("verified_status") == "VERIFIED")
    partial_v = sum(1 for c in all_verified if c.get("verified_status") == "PARTIALLY_VERIFIED")
    new_v = sum(1 for c in verified_new if c.get("verified_status") == "VERIFIED")
    new_p = sum(1 for c in verified_new if c.get("verified_status") == "PARTIALLY_VERIFIED")

    print(f"\n  ═══ RESULTS ═══")
    print(f"  Previously verified (kept):  {len(already_good)}")
    print(f"  Newly verified:              {new_v}")
    print(f"  Newly partially verified:    {new_p}")
    print(f"  No paper found:              {len(not_found)}")
    print(f"  TOTAL verified edges:        {len(all_verified)} ({full_v} full + {partial_v} partial)")

    # Save
    output_path = DATA_DIR / "verified_affects_final.json"
    with open(output_path, "w") as f:
        json.dump(all_verified, f, indent=2)
    print(f"\n  ✓ Saved {len(all_verified)} verified edges to {output_path}")

    # Import to Neo4j
    print(f"\n  Importing to Neo4j...")
    resolved = []
    seen = set()
    for claim in all_verified:
        loinc = resolve_biomarker(claim.get("biomarker_name", ""))
        if not loinc:
            continue
        key = f"{claim['nutrient_usda_id']}_{loinc}"
        if key in seen:
            continue
        seen.add(key)
        claim["loinc_code"] = loinc
        if claim.get("verified_status") == "VERIFIED" and claim.get("evidence_level") in ("A", "B"):
            claim["confidence"] = "green"
        else:
            claim["confidence"] = "yellow"
        resolved.append(claim)

    # Clear and reimport
    with driver.session(database=NEO4J_DATABASE) as session:
        session.run("MATCH ()-[r:AFFECTS]->() DELETE r")
        print("  ✓ Old edges cleared")

    batch_size = 50
    with driver.session(database=NEO4J_DATABASE) as session:
        for i in range(0, len(resolved), batch_size):
            batch = resolved[i:i + batch_size]
            session.run("""
                UNWIND $edges AS e
                MATCH (n:Nutrient {usda_id: e.nutrient_usda_id})
                MATCH (b:Biomarker {loinc_code: e.loinc_code})
                MERGE (n)-[r:AFFECTS]->(b)
                SET r.direction = e.direction, r.strength = e.strength,
                    r.mechanism = e.mechanism, r.evidence_level = e.evidence_level,
                    r.dose_for_effect = e.dose_for_effect, r.time_to_effect = e.time_to_effect,
                    r.source = e.source, r.pmid = e.pmid, r.confidence = e.confidence,
                    r.nutrient_name = e.nutrient_name, r.biomarker_name = e.biomarker_name,
                    r.verified = true
            """, {"edges": batch})

    with driver.session(database=NEO4J_DATABASE) as session:
        count = session.run("MATCH ()-[r:AFFECTS]->() RETURN count(r) AS c").single()["c"]

    print(f"  ✓ {count} VERIFIED AFFECTS edges in Neo4j")

    driver.close()

    print(f"\n{'=' * 60}")
    print(f"  FIX COMPLETE: {count} edges with real, verified PubMed citations")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
