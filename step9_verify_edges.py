"""
Phase 1 — Step 9: Verify AFFECTS Edges Against PubMed
=======================================================
The safety gate. Checks whether our GPT-generated AFFECTS edges
are factually grounded.

For each edge:
1. Is the PMID real? (check PubMed API)
2. Does the paper's title/abstract support the claimed effect?
3. Is the evidence level classification correct?
4. Is the dose realistic?

Uses PubMed E-utilities API (free, no key needed for <3 req/sec)
+ GPT-5.4 to cross-check claims against abstracts.
"""

import json
import time
import re
import urllib.request
import urllib.parse
from pathlib import Path

from openai import OpenAI

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
DATA_DIR = Path(__file__).parent / "data"

client = OpenAI(api_key=OPENAI_API_KEY)


# ─── PubMed API ──────────────────────────────────────────────────────────────

def fetch_pubmed_abstract(pmid: str) -> dict | None:
    """Fetch title + abstract from PubMed for a given PMID."""
    if not pmid or pmid == "verify" or pmid == "unknown" or not pmid.strip().isdigit():
        return None

    url = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pubmed&id={pmid}&retmode=xml"
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            xml = resp.read().decode("utf-8")

        # Extract title
        title_match = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", xml, re.DOTALL)
        title = title_match.group(1).strip() if title_match else ""

        # Extract abstract
        abstract_parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", xml, re.DOTALL)
        abstract = " ".join(part.strip() for part in abstract_parts)

        # Extract journal
        journal_match = re.search(r"<Title>(.*?)</Title>", xml, re.DOTALL)
        journal = journal_match.group(1).strip() if journal_match else ""

        # Extract year
        year_match = re.search(r"<PubDate>.*?<Year>(\d{4})</Year>", xml, re.DOTALL)
        year = year_match.group(1) if year_match else ""

        if title or abstract:
            return {"pmid": pmid, "title": title, "abstract": abstract,
                    "journal": journal, "year": year}
    except Exception as e:
        pass

    return None


def verify_edge_against_abstract(edge: dict, paper: dict) -> dict:
    """Use GPT-5.4 to check if the paper supports the claimed edge."""
    prompt = f"""You are a clinical research auditor. Verify whether this paper supports the claimed nutrient-biomarker relationship.

CLAIMED RELATIONSHIP:
- Nutrient: {edge.get('nutrient_name', 'unknown')}
- Biomarker: {edge.get('biomarker_name', 'unknown')}
- Direction: {edge.get('direction', 'unknown')}
- Strength: {edge.get('strength', 'unknown')}
- Claimed evidence level: {edge.get('evidence_level', 'unknown')}
- Claimed mechanism: {edge.get('mechanism', 'unknown')}
- Claimed dose: {edge.get('dose_for_effect', 'unknown')}

PAPER:
- Title: {paper['title']}
- Journal: {paper['journal']} ({paper['year']})
- Abstract: {paper['abstract'][:2000]}

Answer in JSON:
{{
  "paper_exists": true,
  "supports_direction": true/false (does the paper confirm the nutrient affects the biomarker in the claimed direction?),
  "supports_strength": true/false (is the claimed strength classification appropriate given the study type?),
  "correct_evidence_level": "A"/"B"/"C"/"D" (what evidence level does THIS paper actually represent?),
  "dose_mentioned_in_paper": true/false,
  "dose_matches": true/false (does the claimed dose match what the paper reports?),
  "issues": "any factual problems or overstatements" (empty string if none),
  "verdict": "VERIFIED" / "PARTIALLY_VERIFIED" / "WRONG" / "OVERSTATED"
}}

Be strict. If the paper is a meta-analysis, evidence level should be A. If a single RCT, level B. If observational, level C.
Return ONLY JSON."""

    try:
        response = client.chat.completions.create(
            model="gpt-4.1",
            messages=[
                {"role": "system", "content": "You are a clinical research auditor. Respond only in valid JSON."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"error": str(e)[:100], "verdict": "CHECK_FAILED"}


# ─── Main ────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Step 9: Verify AFFECTS Edges Against PubMed")
    print("=" * 60)

    # Load all AFFECTS edges
    with open(DATA_DIR / "nutrient_biomarker_affects_resolved.json") as f:
        all_edges = json.load(f)

    print(f"  Total AFFECTS edges: {len(all_edges)}")

    # Categorize by PMID status
    has_pmid = [e for e in all_edges if e.get("pmid") and e["pmid"] != "verify"
                and e["pmid"] != "unknown" and e["pmid"].strip().isdigit()]
    needs_verify = [e for e in all_edges if e.get("pmid") in ("verify", "unknown", "", None)
                    or not str(e.get("pmid", "")).strip().isdigit()]

    print(f"  With PMID: {len(has_pmid)}")
    print(f"  Without PMID (marked 'verify'): {len(needs_verify)}")

    # ── Part 1: Check edges WITH PMIDs ──────────────────────────────────────
    # Sample up to 60 for verification (budget-conscious)
    import random
    random.seed(42)
    sample_size = min(60, len(has_pmid))
    sample = random.sample(has_pmid, sample_size)

    print(f"\n  ═══ PART 1: Verifying {sample_size} edges with PMIDs ═══\n")

    results = {"VERIFIED": [], "PARTIALLY_VERIFIED": [], "WRONG": [],
               "OVERSTATED": [], "PMID_NOT_FOUND": [], "CHECK_FAILED": []}
    pmid_cache = {}

    for i, edge in enumerate(sample):
        pmid = str(edge["pmid"]).strip()
        nutrient = edge.get("nutrient_name", "?")
        biomarker = edge.get("biomarker_name", "?")
        direction = edge.get("direction", "?")

        # Fetch from PubMed (with cache)
        if pmid not in pmid_cache:
            paper = fetch_pubmed_abstract(pmid)
            pmid_cache[pmid] = paper
            time.sleep(0.4)  # rate limit
        else:
            paper = pmid_cache[pmid]

        if not paper:
            results["PMID_NOT_FOUND"].append({**edge, "verification": {"verdict": "PMID_NOT_FOUND"}})
            print(f"  ✗ [{i+1}/{sample_size}] PMID {pmid} NOT FOUND — {nutrient} → {biomarker}")
            continue

        # Verify against abstract
        verification = verify_edge_against_abstract(edge, paper)
        verdict = verification.get("verdict", "CHECK_FAILED")

        edge_result = {**edge, "verification": verification, "paper_title": paper["title"][:80]}
        results.get(verdict, results["CHECK_FAILED"]).append(edge_result)

        icon = {"VERIFIED": "✓", "PARTIALLY_VERIFIED": "~", "WRONG": "✗",
                "OVERSTATED": "⚠", "CHECK_FAILED": "?"}.get(verdict, "?")
        issues = verification.get("issues", "")
        issue_text = f" — {issues}" if issues else ""
        print(f"  {icon} [{i+1}/{sample_size}] {verdict:20s} {nutrient:20s} → {biomarker:15s} ({direction}){issue_text}")

        time.sleep(0.5)  # rate limit for OpenAI

    # ── Part 2: Summary ─────────────────────────────────────────────────────
    print(f"\n  ═══ VERIFICATION SUMMARY ═══")
    print(f"  Checked: {sample_size} edges")
    for cat in ["VERIFIED", "PARTIALLY_VERIFIED", "OVERSTATED", "WRONG", "PMID_NOT_FOUND", "CHECK_FAILED"]:
        count = len(results[cat])
        pct = count / sample_size * 100
        icon = {"VERIFIED": "✓", "PARTIALLY_VERIFIED": "~", "WRONG": "✗",
                "OVERSTATED": "⚠", "PMID_NOT_FOUND": "✗", "CHECK_FAILED": "?"}.get(cat, "?")
        print(f"    {icon} {cat:25s} {count:3d} ({pct:.0f}%)")

    verified = len(results["VERIFIED"])
    partial = len(results["PARTIALLY_VERIFIED"])
    accuracy = (verified + partial) / sample_size * 100 if sample_size > 0 else 0
    print(f"\n  Accuracy (verified + partial): {accuracy:.0f}%")

    # ── Part 3: Show all WRONG and OVERSTATED edges ─────────────────────────
    problems = results["WRONG"] + results["OVERSTATED"] + results["PMID_NOT_FOUND"]
    if problems:
        print(f"\n  ═══ PROBLEM EDGES ({len(problems)}) ═══")
        for edge in problems:
            v = edge.get("verification", {})
            print(f"\n  [{v.get('verdict', '?')}] {edge.get('nutrient_name', '?')} → {edge.get('biomarker_name', '?')}")
            print(f"    Direction: {edge.get('direction', '?')} | Strength: {edge.get('strength', '?')} | Evidence: {edge.get('evidence_level', '?')}")
            print(f"    PMID: {edge.get('pmid', '?')}")
            print(f"    Paper: {edge.get('paper_title', 'NOT FOUND')}")
            print(f"    Issues: {v.get('issues', 'PMID not found in PubMed')}")
            if v.get("correct_evidence_level"):
                print(f"    Correct evidence level: {v['correct_evidence_level']} (we said: {edge.get('evidence_level', '?')})")

    # ── Part 4: Edges without PMIDs — what % of total? ──────────────────────
    print(f"\n  ═══ EDGES WITHOUT PMIDS ═══")
    print(f"  {len(needs_verify)} edges have PMID = 'verify' or missing ({len(needs_verify)/len(all_edges)*100:.0f}% of total)")
    print(f"  These need manual literature search to find the correct citation.")

    # Sample some for display
    for edge in needs_verify[:10]:
        print(f"    - {edge.get('nutrient_name', '?'):20s} → {edge.get('biomarker_name', '?'):15s} "
              f"| source: {edge.get('source', 'none')[:60]}")

    # ── Save full results ────────────────────────────────────────────────────
    output = {
        "summary": {
            "total_edges": len(all_edges),
            "edges_with_pmid": len(has_pmid),
            "edges_without_pmid": len(needs_verify),
            "checked": sample_size,
            "verified": len(results["VERIFIED"]),
            "partially_verified": len(results["PARTIALLY_VERIFIED"]),
            "overstated": len(results["OVERSTATED"]),
            "wrong": len(results["WRONG"]),
            "pmid_not_found": len(results["PMID_NOT_FOUND"]),
            "check_failed": len(results["CHECK_FAILED"]),
            "accuracy_pct": accuracy,
        },
        "problem_edges": [
            {k: v for k, v in e.items() if k != "verification"}
            for e in problems
        ],
        "all_results": {cat: [{k: v for k, v in e.items()} for e in edges]
                        for cat, edges in results.items()},
    }

    output_path = DATA_DIR / "edge_verification_results.json"
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, default=str)
    print(f"\n  ✓ Saved verification results to {output_path}")

    # ── Verdict ──────────────────────────────────────────────────────────────
    print(f"\n{'=' * 60}")
    if accuracy >= 85:
        print(f"  ✓ PASS: {accuracy:.0f}% accuracy. KG data is reliable.")
        print(f"    Fix the {len(problems)} problem edges and we're good to ship.")
    elif accuracy >= 70:
        print(f"  ~ MARGINAL: {accuracy:.0f}% accuracy. Some edges need fixing.")
        print(f"    Recommend re-running KG edge generation with stricter prompts.")
    else:
        print(f"  ✗ FAIL: {accuracy:.0f}% accuracy. KG data needs rebuild.")
        print(f"    Too many hallucinated citations. Need to re-generate with verification loop.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
