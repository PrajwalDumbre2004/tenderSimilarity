"""
Document Comparator — Orchestrator Module
==========================================

Finds the most similar document in the cluster system using a user-chosen
comparison strategy: **scope**, **commercial**, or **eligibility**.

Workflow
--------
1. Load the input JSON from the ``results/`` folder.
2. Use ``ClusterSearcher.find_cluster_location()`` to identify the best
   domain and category.
3. Gather every JSON stored in that cluster folder
   (``Clusters/<domain>/<category>/*.json``).
4. Compare the input document against each candidate using the selected
   comparator module.
5. Rank candidates by overall similarity and return the best match.

Public API
----------
- ``find_most_similar(json_path, compare_by) → ComparisonResult``
- ``DocumentComparator(...)`` — full control

CLI::

    python document_comparator.py results/Tender_document_2_all.json --compare-by scope
    python document_comparator.py results/Tender_document_2_all.json --compare-by commercial
    python document_comparator.py results/Tender_document_2_all.json --compare-by eligibility
"""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from google import genai

from cluster_search import (
    ClusterSearcher,
    ClusterLocation,
    _safe_folder_name,
    DEFAULT_CLUSTERS_DIR,
    LLM_MODEL,
)
from comparators.scope_comparator import compare_scope
from comparators.commercial_comparator import compare_commercial_terms
from comparators.eligibility_comparator import compare_eligibility
from comparators.compliance_comparator import compare_compliance

load_dotenv()

# ── Valid comparison modes ────────────────────────────────────────────────────

VALID_MODES = ("scope", "commercial", "eligibility", "compliance")

TOP_K_FOR_LLM = 3  # Number of top candidates to send to LLM for final ranking


# ── LLM Final Comparison Prompt ───────────────────────────────────────────────

LLM_COMPARISON_PROMPT = """You are a senior tender analyst. You will be given two tender documents
in JSON format: a **Reference Tender** and a **Candidate Tender**.

Your task is to compare them on the basis of **{compare_by}** and produce a
similarity assessment.

## COMPARISON FOCUS
- **scope**: Compare the scope of work, activities, industry domain, deliverables.
- **commercial**: Compare commercial / payment / penalty / EMD / pricing terms.
- **eligibility**: Compare eligibility criteria, financial requirements, experience,
  certifications, legal requirements.
- **compliance**: Compare compliance requirements — strict vs strict, relaxed vs relaxed.

Only focus on the **{compare_by}** aspect.

## OUTPUT SCHEMA  (return ONLY this JSON, no markdown fences, no commentary)
{{
  "similarity_score": <float 0-100>,
  "key_matches": ["<brief description of major matching points>"],
  "key_differences": ["<brief description of major differences>"],
  "reasoning": "<1-3 sentence overall justification for the score>"
}}

## REFERENCE TENDER
{reference_json}

## CANDIDATE TENDER
{candidate_json}
"""


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class CandidateResult:
    """Comparison result for a single candidate document."""
    document_name: str
    file_path: str
    overall_similarity: float
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMRefinedResult:
    """Result of the LLM-based final comparison for a single candidate."""
    document_name: str
    file_path: str
    comparator_score: float
    llm_score: float
    key_matches: List[str] = field(default_factory=list)
    key_differences: List[str] = field(default_factory=list)
    reasoning: str = ""


@dataclass
class ComparisonResult:
    """Final result: the most-similar document found."""
    success: bool
    input_document: str
    compare_by: str
    domain: str = ""
    category: str = ""
    best_match: Optional[CandidateResult] = None
    all_candidates: List[CandidateResult] = field(default_factory=list)
    llm_best_match: Optional[LLMRefinedResult] = None
    llm_top_candidates: List[LLMRefinedResult] = field(default_factory=list)
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ── Helpers ───────────────────────────────────────────────────────────────────

def _extract_scope_data(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the scope_vectors block from a result JSON.

    Supports both:
      - { "scope": { "SCOPE": { "scope_vectors": {...} } } }   (results JSON)
      - { "SCOPE": { "scope_vectors": {...} } }                (cluster JSON)
    """
    scope_block = doc.get("scope", doc)
    inner = scope_block.get("SCOPE", scope_block)
    return inner  # compare_scope expects {"scope_vectors": {"activities": [...]}}


def _extract_commercial_data(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the commercialTerms block from a result JSON.

    Supports both:
      - { "commercial": { "commercialTerms": {...} } }   (results JSON)
      - { "commercialTerms": {...} }                     (cluster JSON)
    """
    commercial_block = doc.get("commercial", doc)
    return commercial_block  # compare_commercial_terms expects {"commercialTerms": {...}}


def _extract_eligibility_data(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the eligibilityCriteria block from a result JSON.

    Supports both:
      - { "eligibility": { "eligibilityCriteria": {...} } }   (results JSON)
      - { "eligibilityCriteria": {...} }                     (cluster JSON)
    """
    eligibility_block = doc.get("eligibility", doc)
    return eligibility_block  # compare_eligibility expects {"eligibilityCriteria": {...}}


def _extract_compliance_data(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Extract the compliance block from a result JSON.

    Supports both:
      - { "compliance": { "compliance": { "strict": [...], "relaxed": [...] } } }  (results JSON)
      - { "compliance": { "strict": [...], "relaxed": [...] } }                   (cluster JSON)
    """
    compliance_block = doc.get("compliance", doc)
    return compliance_block  # compare_compliance expects {"compliance": {"strict": [], "relaxed": []}}


# ── LLM Comparison Helper ─────────────────────────────────────────────────────

def _parse_llm_json(raw: str) -> Dict[str, Any]:
    """Extract JSON from LLM response, stripping markdown fences if present."""
    cleaned = raw.strip()
    # Remove ```json ... ``` fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    return json.loads(cleaned)


def _llm_compare_pair(
    gemini_client: genai.Client,
    input_doc: Dict[str, Any],
    candidate_doc: Dict[str, Any],
    compare_by: str,
) -> Dict[str, Any]:
    """Ask LLM to compare two documents and return a similarity assessment.

    Returns a dict with keys: similarity_score, key_matches, key_differences, reasoning.
    """
    # Build focused JSON subsets to keep prompt small
    if compare_by == "scope":
        ref_data = _extract_scope_data(input_doc)
        cand_data = _extract_scope_data(candidate_doc)
    elif compare_by == "commercial":
        ref_data = _extract_commercial_data(input_doc)
        cand_data = _extract_commercial_data(candidate_doc)
    elif compare_by == "eligibility":
        ref_data = _extract_eligibility_data(input_doc)
        cand_data = _extract_eligibility_data(candidate_doc)
    elif compare_by == "compliance":
        ref_data = _extract_compliance_data(input_doc)
        cand_data = _extract_compliance_data(candidate_doc)
    else:
        ref_data = input_doc
        cand_data = candidate_doc

    prompt = LLM_COMPARISON_PROMPT.format(
        compare_by=compare_by,
        reference_json=json.dumps(ref_data, indent=2, default=str),
        candidate_json=json.dumps(cand_data, indent=2, default=str),
    )

    response = gemini_client.models.generate_content(
        model=LLM_MODEL, contents=prompt
    )
    raw = response.text.strip()

    try:
        result = _parse_llm_json(raw)
    except (json.JSONDecodeError, ValueError):
        result = {
            "similarity_score": 0.0,
            "key_matches": [],
            "key_differences": [],
            "reasoning": f"LLM response could not be parsed: {raw[:200]}",
        }

    return result


# ── Comparator Dispatch ───────────────────────────────────────────────────────

def _run_comparison(
    input_doc: Dict[str, Any],
    candidate_doc: Dict[str, Any],
    compare_by: str,
) -> Dict[str, Any]:
    """Run the selected comparator and return the result dict.

    Returns a dict that always contains an ``overall_similarity`` key (0-100).
    """
    if compare_by == "scope":
        input_data = _extract_scope_data(input_doc)
        cand_data = _extract_scope_data(candidate_doc)
        return compare_scope(input_data, cand_data)

    elif compare_by == "commercial":
        input_data = _extract_commercial_data(input_doc)
        cand_data = _extract_commercial_data(candidate_doc)
        return compare_commercial_terms(input_data, cand_data)

    elif compare_by == "eligibility":
        input_data = _extract_eligibility_data(input_doc)
        cand_data = _extract_eligibility_data(candidate_doc)
        return compare_eligibility(input_data, cand_data)

    elif compare_by == "compliance":
        input_data = _extract_compliance_data(input_doc)
        cand_data = _extract_compliance_data(candidate_doc)
        return compare_compliance(input_data, cand_data)

    else:
        raise ValueError(f"Unknown compare_by mode: {compare_by!r}")


# ── Document Comparator ──────────────────────────────────────────────────────

class DocumentComparator:
    """
    Orchestrates cluster-based document comparison.

    1. Locates the best cluster (domain + category) using the LLM.
    2. Loads all candidate JSONs in that cluster folder.
    3. Compares the input document against each candidate using the
       chosen comparator (scope / commercial / eligibility).
    4. Returns the most similar document with full details.
    """

    def __init__(self, clusters_root: Path | str = None):
        self.clusters_root = Path(clusters_root or DEFAULT_CLUSTERS_DIR)
        self._searcher = ClusterSearcher(clusters_root=self.clusters_root)
        self._gemini_client: Optional[genai.Client] = None

    def initialize(self) -> bool:
        """Initialize the underlying cluster searcher (Qdrant + Gemini)."""
        ok = self._searcher.initialize()
        if ok:
            # Reuse Gemini client from the searcher, or create our own
            self._gemini_client = self._searcher.gemini_client
        if self._gemini_client is None:
            api_key = os.getenv("GOOGLE_API_KEY")
            if api_key:
                self._gemini_client = genai.Client(api_key=api_key)
        return ok

    # ── Core: find most similar document ──────────────────────────────────

    def compare(
        self,
        json_path: str | Path,
        compare_by: str,
    ) -> ComparisonResult:
        """
        End-to-end comparison.

        Args:
            json_path:  Path to the input JSON (typically inside ``results/``).
            compare_by: One of ``"scope"``, ``"commercial"``, ``"eligibility"``.

        Returns:
            ComparisonResult with the best-matching document and all rankings.
        """
        json_path = Path(json_path)
        compare_by = compare_by.strip().lower()

        if compare_by not in VALID_MODES:
            return ComparisonResult(
                success=False,
                input_document=str(json_path),
                compare_by=compare_by,
                error=f"Invalid compare_by mode: {compare_by!r}. "
                      f"Choose from: {', '.join(VALID_MODES)}",
            )

        # ── Load input JSON ───────────────────────────────────────────────
        if not json_path.exists():
            return ComparisonResult(
                success=False,
                input_document=str(json_path),
                compare_by=compare_by,
                error=f"File not found: {json_path}",
            )

        try:
            input_doc = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            return ComparisonResult(
                success=False,
                input_document=str(json_path),
                compare_by=compare_by,
                error=f"Failed to read JSON: {e}",
            )

        document_name = input_doc.get("file_name", json_path.stem)

        # ── Step 1: Locate best cluster ────────────────────────────────────
        industry = (
            input_doc
            .get("scope", {})
            .get("SCOPE", {})
            .get("industry", {})
        )

        if not industry:
            return ComparisonResult(
                success=False,
                input_document=document_name,
                compare_by=compare_by,
                error="Input JSON has no 'scope.SCOPE.industry' block.",
            )

        print(f"\n{'=' * 65}")
        print(f"  DOCUMENT COMPARATOR  —  compare by: {compare_by.upper()}")
        print(f"{'=' * 65}")
        print(f"  Input : {document_name}")
        print(f"  Domain: {industry.get('domain', '?')} / {industry.get('category', '?')}")

        print(f"\n[1/3] Locating best cluster …")
        location: ClusterLocation | None = self._searcher.find_cluster_location(
            industry
        )

        if location is None:
            return ComparisonResult(
                success=False,
                input_document=document_name,
                compare_by=compare_by,
                error="No clusters exist in the system yet.",
            )

        print(f"  → {location.domain} / {location.category} "
              f"({location.document_count} docs)")
        print(f"  Reasoning: {location.reasoning}")

        # ── Step 2: Gather candidate JSONs from the cluster folder ─────────
        category_folder = (
            self.clusters_root
            / _safe_folder_name(location.domain)
            / _safe_folder_name(location.category)
        )

        print(f"\n[2/4] Loading candidates from: {category_folder}")

        if not category_folder.exists():
            return ComparisonResult(
                success=False,
                input_document=document_name,
                compare_by=compare_by,
                domain=location.domain,
                category=location.category,
                error=f"Cluster folder not found: {category_folder}",
            )

        candidate_files = sorted(category_folder.glob("*.json"))

        # Exclude the input document itself (match by file_name)
        input_file_stem = json_path.stem
        candidate_files = [
            f for f in candidate_files if f.stem != input_file_stem
        ]

        if not candidate_files:
            return ComparisonResult(
                success=False,
                input_document=document_name,
                compare_by=compare_by,
                domain=location.domain,
                category=location.category,
                error="No other documents found in the cluster to compare against.",
            )

        print(f"  Found {len(candidate_files)} candidate(s):")
        for cf in candidate_files:
            print(f"    • {cf.name}")

        # ── Step 3: Compare input vs. each candidate ───────────────────────
        print(f"\n[3/4] Comparing using {compare_by} comparator …")

        all_candidates: List[CandidateResult] = []

        for cand_file in candidate_files:
            try:
                cand_doc = json.loads(cand_file.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError) as e:
                print(f"  ⚠ Skipping {cand_file.name}: {e}")
                continue

            cand_name = cand_doc.get("file_name", cand_file.stem)
            print(f"\n  Comparing with: {cand_name}")

            try:
                result = _run_comparison(input_doc, cand_doc, compare_by)
            except Exception as e:
                print(f"    ✗ Comparison failed: {e}")
                continue

            score = result.get("overall_similarity", 0.0)
            print(f"    Overall similarity: {score:.2f} / 100")

            all_candidates.append(
                CandidateResult(
                    document_name=cand_name,
                    file_path=str(cand_file),
                    overall_similarity=round(score, 2),
                    details=result,
                )
            )

        if not all_candidates:
            return ComparisonResult(
                success=False,
                input_document=document_name,
                compare_by=compare_by,
                domain=location.domain,
                category=location.category,
                error="All comparisons failed.",
            )

        # ── Rank by overall_similarity (descending) ───────────────────────
        all_candidates.sort(key=lambda c: c.overall_similarity, reverse=True)
        best = all_candidates[0]

        print(f"\n  Comparator Best Match: {best.document_name}")
        print(f"    Similarity : {best.overall_similarity:.2f} / 100")

        # ── Step 4: LLM final ranking of top-K candidates ─────────────────
        top_k = all_candidates[:TOP_K_FOR_LLM]
        llm_results: List[LLMRefinedResult] = []

        if self._gemini_client and len(top_k) > 0:
            print(f"\n[4/4] LLM final comparison of top {len(top_k)} candidate(s) …")

            for i, cand in enumerate(top_k, 1):
                print(f"\n  [{i}/{len(top_k)}] LLM comparing with: {cand.document_name}")
                try:
                    cand_doc = json.loads(
                        Path(cand.file_path).read_text(encoding="utf-8")
                    )
                    llm_result = _llm_compare_pair(
                        self._gemini_client, input_doc, cand_doc, compare_by
                    )

                    llm_score = float(llm_result.get("similarity_score", 0.0))
                    print(f"    LLM similarity: {llm_score:.2f} / 100")
                    print(f"    Reasoning: {llm_result.get('reasoning', 'N/A')}")

                    llm_results.append(
                        LLMRefinedResult(
                            document_name=cand.document_name,
                            file_path=cand.file_path,
                            comparator_score=cand.overall_similarity,
                            llm_score=llm_score,
                            key_matches=llm_result.get("key_matches", []),
                            key_differences=llm_result.get("key_differences", []),
                            reasoning=llm_result.get("reasoning", ""),
                        )
                    )
                except Exception as e:
                    print(f"    ✗ LLM comparison failed: {e}")

            # Rank by LLM score
            llm_results.sort(key=lambda r: r.llm_score, reverse=True)
        else:
            print("\n  ⚠ LLM client not available — skipping final LLM ranking.")

        llm_best = llm_results[0] if llm_results else None

        # ── Summary ───────────────────────────────────────────────────────
        print(f"\n{'=' * 65}")
        if llm_best:
            print(f"  ✓ FINAL BEST MATCH (LLM verified): {llm_best.document_name}")
            print(f"    Comparator Score : {llm_best.comparator_score:.2f} / 100")
            print(f"    LLM Score        : {llm_best.llm_score:.2f} / 100")
        else:
            print(f"  ✓ BEST MATCH (comparator only): {best.document_name}")
            print(f"    Similarity : {best.overall_similarity:.2f} / 100")
        print(f"    Compared by: {compare_by}")
        print(f"{'=' * 65}")

        return ComparisonResult(
            success=True,
            input_document=document_name,
            compare_by=compare_by,
            domain=location.domain,
            category=location.category,
            best_match=best,
            all_candidates=all_candidates,
            llm_best_match=llm_best,
            llm_top_candidates=llm_results,
        )


# ── Convenience Function ──────────────────────────────────────────────────────

def find_most_similar(
    json_path: str | Path,
    compare_by: str,
    clusters_root: str | Path = None,
) -> ComparisonResult:
    """
    One-liner: find the most similar document by scope, commercial, or eligibility.

    Args:
        json_path:     Path to the input JSON (from ``results/``).
        compare_by:    ``"scope"`` | ``"commercial"`` | ``"eligibility"``
        clusters_root: Root of the Clusters folder (default: ``./Clusters``).

    Returns:
        ComparisonResult with the best match and all candidate rankings.
    """
    comparator = DocumentComparator(clusters_root=clusters_root)
    if not comparator.initialize():
        return ComparisonResult(
            success=False,
            input_document=str(json_path),
            compare_by=compare_by,
            error="Failed to initialize (check Qdrant / Gemini API key).",
        )
    return comparator.compare(json_path, compare_by)


# ── Pretty Printer ────────────────────────────────────────────────────────────

def _print_report(result: ComparisonResult) -> None:
    """Pretty-print the comparison result to stdout."""
    print(f"\n{'=' * 65}")
    if result.success:
        print(f"  ✅  COMPARISON RESULT  ({result.compare_by.upper()})")
    else:
        print(f"  ❌  COMPARISON FAILED  ({result.compare_by.upper()})")
    print(f"{'=' * 65}")

    print(f"  Input document : {result.input_document}")
    if result.domain:
        print(f"  Cluster        : {result.domain} / {result.category}")

    if result.error:
        print(f"  Error          : {result.error}")
        return

    if result.best_match:
        print(f"\n  BEST MATCH     : {result.best_match.document_name}")
        print(f"  Similarity     : {result.best_match.overall_similarity:.2f} / 100")

    if len(result.all_candidates) > 1:
        print(f"\n  --- All Candidates (comparator ranked) ---")
        for i, cand in enumerate(result.all_candidates, 1):
            print(f"    {i}. {cand.document_name:<50s}  "
                  f"{cand.overall_similarity:>6.2f} / 100")

    # LLM-refined results
    if result.llm_top_candidates:
        print(f"\n  --- LLM Final Ranking (top {len(result.llm_top_candidates)}) ---")
        for i, lr in enumerate(result.llm_top_candidates, 1):
            print(f"    {i}. {lr.document_name:<50s}  "
                  f"LLM: {lr.llm_score:>6.2f}  "
                  f"Comparator: {lr.comparator_score:>6.2f}")
        if result.llm_best_match:
            print(f"\n  FINAL BEST (LLM): {result.llm_best_match.document_name}")
            print(f"    LLM Score    : {result.llm_best_match.llm_score:.2f} / 100")
            print(f"    Matches      : {', '.join(result.llm_best_match.key_matches[:3]) or 'N/A'}")
            print(f"    Differences  : {', '.join(result.llm_best_match.key_differences[:3]) or 'N/A'}")
            print(f"    Reasoning    : {result.llm_best_match.reasoning}")

    # Print detailed breakdown for best match
    if result.best_match and result.best_match.details:
        details = result.best_match.details
        print(f"\n  --- Detailed Breakdown ({result.compare_by}) ---")

        if result.compare_by == "scope":
            print(f"    Embedding Score : {details.get('embedding_score', 'N/A')}")
            print(f"    BM25 Score      : {details.get('bm25_score', 'N/A')}")

        elif result.compare_by == "commercial":
            for sec, score in details.get("section_scores", {}).items():
                weight = details.get("weights_used", {}).get(sec, 0)
                print(f"    {sec:<30s}  {score:>6.2f}  (weight: {weight:.3f})")

        elif result.compare_by == "eligibility":
            for cat, score in details.get("category_scores", {}).items():
                weight = details.get("weights_used", {}).get(cat, 0)
                print(f"    {cat:<30s}  {score:>6.2f}  (weight: {weight:.3f})")

        elif result.compare_by == "compliance":
            print(f"    Strict  Score : {details.get('strict_score', 'N/A')}")
            print(f"    Relaxed Score : {details.get('relaxed_score', 'N/A')}")

    print()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Find the most similar document by scope, commercial terms, "
                    "eligibility criteria, or compliance requirements.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python document_comparator.py results/Tender_document_2_all.json --compare-by scope
  python document_comparator.py results/Tender_document_2_all.json --compare-by commercial
  python document_comparator.py results/Tender_document_2_all.json --compare-by eligibility
  python document_comparator.py results/Tender_document_2_all.json --compare-by compliance
        """,
    )

    parser.add_argument(
        "json_path",
        type=str,
        help="Path to the input JSON file (inside the results/ folder).",
    )
    parser.add_argument(
        "--compare-by",
        type=str,
        required=True,
        choices=VALID_MODES,
        help="Comparison strategy: scope | commercial | eligibility | compliance",
    )
    parser.add_argument(
        "--clusters-dir",
        type=str,
        default=None,
        help="Root of the Clusters folder (default: ./Clusters).",
    )
    parser.add_argument(
        "--save-report",
        action="store_true",
        default=False,
        help="Save the full comparison report as JSON next to the input file.",
    )

    args = parser.parse_args()

    result = find_most_similar(
        json_path=args.json_path,
        compare_by=args.compare_by,
        clusters_root=args.clusters_dir,
    )

    _print_report(result)

    if args.save_report and result.success:
        from dataclasses import asdict
        report_path = Path(args.json_path).with_suffix(
            f".{args.compare_by}_comparison.json"
        )
        report_data = {
            "input_document": result.input_document,
            "compare_by": result.compare_by,
            "domain": result.domain,
            "category": result.category,
            "best_match": {
                "document_name": result.best_match.document_name,
                "overall_similarity": result.best_match.overall_similarity,
                "details": result.best_match.details,
            } if result.best_match else None,
            "all_candidates": [
                {
                    "document_name": c.document_name,
                    "overall_similarity": c.overall_similarity,
                }
                for c in result.all_candidates
            ],
            "llm_best_match": {
                "document_name": result.llm_best_match.document_name,
                "comparator_score": result.llm_best_match.comparator_score,
                "llm_score": result.llm_best_match.llm_score,
                "key_matches": result.llm_best_match.key_matches,
                "key_differences": result.llm_best_match.key_differences,
                "reasoning": result.llm_best_match.reasoning,
            } if result.llm_best_match else None,
            "llm_top_candidates": [
                {
                    "document_name": lr.document_name,
                    "comparator_score": lr.comparator_score,
                    "llm_score": lr.llm_score,
                    "reasoning": lr.reasoning,
                }
                for lr in result.llm_top_candidates
            ],
            "timestamp": result.timestamp,
        }
        report_path.write_text(
            json.dumps(report_data, indent=2, default=str),
            encoding="utf-8",
        )
        print(f"  Report saved to: {report_path}")

    if not result.success:
        sys.exit(1)
