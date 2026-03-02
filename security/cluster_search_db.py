"""
Cluster Search DB Module
========================

Drop-in replacement for ``cluster_search.py`` that reads cluster data from
PostgreSQL (via ``ClusterManagerDB``) instead of the filesystem.

Given a SCOPE JSON, this module:

1. **Locates the best cluster** — Uses LLM + the DB registry to find
   the domain/category where the most similar documents reside.
2. **Vector-based top-3** — Embeds the input document's activities, queries
   the domain's Qdrant collection filtered by category, and selects the
   top 3 most similar documents by cosine similarity.
3. **LLM comparison → best match** — Sends those 3 candidates to the LLM
   comparator and returns the single most-similar document with full
   comparison details.

Public API (same shape as the original ``cluster_search.py``)
--------------------------------------------------------------
- ``find_best_match(json_path) → BestMatchResult``  — one-liner
- ``ClusterSearcherDB(...)``                         — full control

CLI::

    python cluster_search_db.py path/to/scope.json
"""

import os
import sys
import json
import re
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field
from collections import defaultdict

from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchValue
from google import genai

from cluster_manager_db import ClusterManagerDB

load_dotenv()

# ── Configuration ─────────────────────────────────────────────────────────────

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
LLM_MODEL = os.getenv("LLM_MODEL", "gemini-2.5-pro")

EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIM = 3072
DENSE_VECTOR_NAME = "dense"


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class ClusterLocation:
    """Result of finding the best cluster for a document."""
    domain: str
    category: str
    collection_name: str
    reasoning: str
    document_count: int = 0


@dataclass
class CandidateDocument:
    """A candidate document found via vector search."""
    document_name: str
    document_id: str
    category: str
    similarity_score: float
    matched_activities: int
    json_path: str = ""


@dataclass
class BestMatchResult:
    """Final result: the single best-matching document."""
    success: bool
    input_document: str
    cluster_location: Optional[ClusterLocation] = None
    candidates: List[CandidateDocument] = field(default_factory=list)
    best_match: Optional[Dict[str, Any]] = None
    comparison_details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ── Helpers ───────────────────────────────────────────────────────────────────

def _normalize_collection_name(domain: str) -> str:
    """Convert domain name to a valid Qdrant collection name."""
    name = re.sub(r'[^a-z0-9_]', '_', domain.lower())
    name = re.sub(r'_+', '_', name).strip('_')
    if name and not name[0].isalpha():
        name = 'domain_' + name
    return name or 'general'


def _safe_folder_name(name: str) -> str:
    """Convert a human-readable name to a filesystem-safe folder name.
    Kept for downstream compatibility (document_comparator imports this).
    """
    safe = re.sub(r'[<>:"/\\|?*]', '_', name)
    safe = safe.replace(' ', '_')
    safe = re.sub(r'_+', '_', safe).strip('_')
    return safe


def _parse_llm_json(raw: str) -> Dict[str, Any]:
    """Strip markdown fences and parse JSON."""
    text = raw.strip()
    for fence in ("```json", "```"):
        if text.startswith(fence):
            text = text[len(fence):]
    if text.endswith("```"):
        text = text[:-3]
    return json.loads(text.strip())


# ── LLM Prompt for Cluster Location ──────────────────────────────────────────

CLUSTER_LOCATE_PROMPT = """You are an expert document classification system.

You will receive:
1. CLUSTER_REGISTRY – a JSON listing every domain and its categories with
   document counts currently stored in the system.
2. NEW_DOCUMENT_INDUSTRY – the "industry" section from a new tender SCOPE JSON.

Your task is to find the cluster (domain + category) where the MOST SIMILAR
documents to this new document are likely stored.

## IMPORTANT RULES
- You MUST always return a result, even if no cluster is a perfect match.
- Choose the CLOSEST matching domain and category, even if similarity is low.
- If the document is completely new, pick the cluster with the best partial match.
- NEVER say "no match" — always pick the best available option.

## RESPONSE FORMAT
Return ONLY this JSON, no markdown fences, no commentary:
{
  "domain": "<exact domain name from registry>",
  "category": "<exact category name from registry>",
  "reasoning": "<1-2 sentences explaining why this is the closest match>"
}
"""


# ── Cluster Searcher (DB-backed) ─────────────────────────────────────────────

class ClusterSearcherDB:
    """
    Searches clusters to find the most similar documents to an input JSON.
    Reads cluster registry and document data from PostgreSQL.
    """

    def __init__(
        self,
        db_manager: ClusterManagerDB = None,
        qdrant_host: str = None,
        qdrant_port: int = None,
    ):
        self._db = db_manager or ClusterManagerDB()
        self.qdrant_host = qdrant_host or QDRANT_HOST
        self.qdrant_port = qdrant_port or QDRANT_PORT

        self.qdrant_client: Optional[QdrantClient] = None
        self.gemini_client: Optional[genai.Client] = None

    def initialize(self) -> bool:
        """Initialize Qdrant and Gemini clients."""
        try:
            self.qdrant_client = QdrantClient(
                host=self.qdrant_host, port=self.qdrant_port
            )
            self.qdrant_client.get_collections()
            print(f"✓ Connected to Qdrant at {self.qdrant_host}:{self.qdrant_port}")

            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY env var required")
            self.gemini_client = genai.Client(api_key=api_key)
            print("✓ Initialized Gemini client")

            return True
        except Exception as e:
            print(f"✗ Initialization failed: {e}")
            return False

    def close(self):
        """Close the underlying DB connection."""
        self._db.close()

    # ── Step 1: Find best cluster location ────────────────────────────────────

    def find_cluster_location(
        self, industry: Dict[str, str]
    ) -> Optional[ClusterLocation]:
        """
        Use LLM + DB registry to find the best-matching cluster.
        Returns None only if no clusters exist at all.
        """
        # ---- CHANGED: read from PostgreSQL instead of cluster_info.json ----
        info = self._db.get_cluster_info()

        if not info.get("domains"):
            print("  ⚠ Cluster registry is empty")
            return None

        # Build compact registry for LLM
        registry_summary = {
            "total_documents": info.get("total_documents", 0),
            "domains": [
                {
                    "name": d["name"],
                    "categories": [
                        {"name": c["name"], "document_count": c.get("document_count", 0)}
                        for c in d.get("categories", [])
                    ],
                }
                for d in info.get("domains", [])
            ],
        }

        prompt = f"""{CLUSTER_LOCATE_PROMPT}

## CLUSTER_REGISTRY
{json.dumps(registry_summary, indent=2)}

## NEW_DOCUMENT_INDUSTRY
{json.dumps(industry, indent=2)}
"""

        response = self.gemini_client.models.generate_content(
            model=LLM_MODEL, contents=prompt
        )
        raw = response.text.strip()

        try:
            decision = _parse_llm_json(raw)
        except json.JSONDecodeError:
            first_domain = info["domains"][0]
            first_cat = (
                first_domain["categories"][0]
                if first_domain["categories"]
                else {"name": "General", "document_count": 0}
            )
            decision = {
                "domain": first_domain["name"],
                "category": first_cat["name"],
                "reasoning": "LLM response unparseable; defaulted to first cluster.",
            }

        domain_name = decision.get("domain", "")
        category_name = decision.get("category", "")

        # Verify the domain/category actually exists
        doc_count = 0
        found = False
        for d in info.get("domains", []):
            if d["name"].lower() == domain_name.lower():
                for c in d.get("categories", []):
                    if c["name"].lower() == category_name.lower():
                        doc_count = c.get("document_count", 0)
                        domain_name = d["name"]
                        category_name = c["name"]
                        found = True
                        break
                break

        if not found:
            for d in info.get("domains", []):
                if d.get("categories"):
                    domain_name = d["name"]
                    category_name = d["categories"][0]["name"]
                    doc_count = d["categories"][0].get("document_count", 0)
                    decision["reasoning"] += " (Adjusted: LLM-suggested cluster not found.)"
                    break

        collection_name = _normalize_collection_name(domain_name)

        return ClusterLocation(
            domain=domain_name,
            category=category_name,
            collection_name=collection_name,
            reasoning=decision.get("reasoning", ""),
            document_count=doc_count,
        )

    # ── Step 2: Find top-3 via dense vector search ────────────────────────────

    def find_top_candidates(
        self,
        activities: List[str],
        location: ClusterLocation,
        input_document_id: str = "",
        top_k: int = 3,
    ) -> List[CandidateDocument]:
        """
        Embed the input document's activities, query Qdrant for the
        domain collection filtered by category, and return top-K
        most similar documents (aggregated across all activities).
        """
        collection_name = location.collection_name

        # Check collection exists
        try:
            collections = self.qdrant_client.get_collections().collections
            if not any(c.name == collection_name for c in collections):
                print(f"  ⚠ Collection '{collection_name}' not found in Qdrant")
                return []
        except Exception as e:
            print(f"  ⚠ Error checking collections: {e}")
            return []

        # Embed each activity and search
        doc_scores: Dict[str, Dict[str, Any]] = defaultdict(
            lambda: {
                "total_score": 0.0,
                "matched_activities": 0,
                "document_name": "",
                "document_id": "",
                "category": "",
            }
        )

        category_filter = Filter(
            must=[
                FieldCondition(
                    key="category",
                    match=MatchValue(value=location.category),
                )
            ]
        )

        for idx, activity in enumerate(activities):
            text_to_embed = activity.replace("_", " ")

            try:
                embedding = self._embed_text(text_to_embed)

                results = self.qdrant_client.query_points(
                    collection_name=collection_name,
                    query=embedding,
                    using=DENSE_VECTOR_NAME,
                    query_filter=category_filter,
                    limit=20,
                    with_payload=True,
                )

                for point in results.points:
                    doc_id = point.payload.get("document_id", "")
                    doc_name = point.payload.get("document_name", "")

                    # Skip self-matches
                    if doc_id == input_document_id:
                        continue

                    entry = doc_scores[doc_id]
                    entry["total_score"] += point.score
                    entry["matched_activities"] += 1
                    entry["document_name"] = doc_name
                    entry["document_id"] = doc_id
                    entry["category"] = point.payload.get("category", "")

            except Exception as e:
                print(f"  ⚠ Search failed for activity '{activity}': {e}")
                continue

        if not doc_scores:
            print("  ⚠ No candidate documents found via vector search")
            return []

        # Rank by average score
        ranked = sorted(
            doc_scores.values(),
            key=lambda d: d["total_score"] / max(d["matched_activities"], 1),
            reverse=True,
        )

        candidates = []
        for doc in ranked[:top_k]:
            avg_score = doc["total_score"] / max(doc["matched_activities"], 1)
            candidates.append(
                CandidateDocument(
                    document_name=doc["document_name"],
                    document_id=doc["document_id"],
                    category=doc["category"],
                    similarity_score=round(avg_score, 4),
                    matched_activities=doc["matched_activities"],
                )
            )

        return candidates

    # ── Step 3: LLM comparison of top-3 → pick best ─────────────────────────

    def compare_with_candidates(
        self,
        input_scope: Dict[str, Any],
        candidates: List[CandidateDocument],
        cluster_location: ClusterLocation,
    ) -> Dict[str, Any]:
        """
        Load the candidate JSONs from PostgreSQL, compare each with the
        input using the LLM, and return the best match with full
        comparison details.
        """
        from llm_scope_comparator import (
            GeminiClient as ComparatorClient,
            extract_scope_summary,
        )

        comparator = ComparatorClient()
        best_result = None
        best_score = -1
        all_comparisons = []

        for cand in candidates:
            # ---- CHANGED: load candidate JSON from DB instead of filesystem ----
            cand_scope = self._db.get_document_by_id(cand.document_id)

            if cand_scope is None:
                print(f"  ⚠ Could not load JSON for candidate: {cand.document_name}")
                continue

            # Run LLM comparison
            print(
                f"  Comparing with: {cand.document_name} "
                f"(vector score: {cand.similarity_score})"
            )
            try:
                comparison = comparator.compare(input_scope, cand_scope)
            except ValueError as e:
                print(f"    ✗ LLM comparison failed: {e}")
                continue

            comp_data = comparison.get("comparison", comparison)
            llm_score = comp_data.get("overall_similarity_score", 0)

            comparison_entry = {
                "candidate_document": cand.document_name,
                "candidate_document_id": cand.document_id,
                "vector_similarity_score": cand.similarity_score,
                "llm_similarity_score": llm_score,
                "comparison": comparison,
            }
            all_comparisons.append(comparison_entry)

            if llm_score > best_score:
                best_score = llm_score
                best_result = comparison_entry

        return {
            "best_match": best_result,
            "all_comparisons": all_comparisons,
            "candidates_compared": len(all_comparisons),
        }

    # ── Main: end-to-end search ──────────────────────────────────────────────

    def search(self, json_path: Path | str) -> BestMatchResult:
        """
        End-to-end search: locate cluster → vector top-3 → LLM best match.

        Args:
            json_path: Path to the input SCOPE JSON file.

        Returns:
            BestMatchResult with the single best-matching document.
        """
        json_path = Path(json_path)
        if not json_path.exists():
            return BestMatchResult(
                success=False,
                input_document="",
                error=f"File not found: {json_path}",
            )

        # Load input JSON
        try:
            input_data = json.loads(json_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            return BestMatchResult(
                success=False,
                input_document="",
                error=f"Failed to read JSON: {e}",
            )

        document_name = input_data.get("document_name", json_path.stem)
        scope = input_data.get("SCOPE", {})
        document_id = scope.get("document_id", "")
        industry = scope.get("industry", {})
        vectors = scope.get("scope_vectors", {})
        activities = vectors.get("activities", [])

        print(f"\n{'=' * 60}")
        print("CLUSTER SEARCH — FIND BEST MATCH  (DB-backed)")
        print(f"{'=' * 60}")
        print(f"Input Document: {document_name}")
        print(f"Industry      : {industry.get('domain', '?')} / {industry.get('category', '?')}")
        print(f"Activities    : {len(activities)}")

        # ── Step 1: Find cluster location ─────────────────────────────────────
        print(f"\n[1/3] Locating best cluster …")
        location = self.find_cluster_location(industry)

        if location is None:
            return BestMatchResult(
                success=False,
                input_document=document_name,
                error="No clusters exist in the system yet.",
            )

        print(
            f"  → {location.domain} / {location.category} "
            f"({location.document_count} docs)"
        )
        print(f"  Reasoning: {location.reasoning}")

        if location.document_count == 0:
            return BestMatchResult(
                success=False,
                input_document=document_name,
                cluster_location=location,
                error=f"No documents in cluster {location.domain}/{location.category}",
            )

        # ── Step 2: Vector search for top-3 ───────────────────────────────────
        print(f"\n[2/3] Searching Qdrant for top-3 candidates …")
        candidates = self.find_top_candidates(
            activities=activities,
            location=location,
            input_document_id=document_id,
            top_k=3,
        )

        if not candidates:
            return BestMatchResult(
                success=False,
                input_document=document_name,
                cluster_location=location,
                error="No candidates found via vector search.",
            )

        print(f"  Found {len(candidates)} candidate(s):")
        for i, c in enumerate(candidates, 1):
            print(
                f"    {i}. {c.document_name} "
                f"(score: {c.similarity_score}, "
                f"matched: {c.matched_activities} activities)"
            )

        # ── Step 3: LLM comparison for best match ─────────────────────────────
        print(f"\n[3/3] LLM comparison of top candidates …")
        comparison_result = self.compare_with_candidates(
            input_scope=input_data,
            candidates=candidates,
            cluster_location=location,
        )

        best = comparison_result.get("best_match")

        if best is None:
            return BestMatchResult(
                success=False,
                input_document=document_name,
                cluster_location=location,
                candidates=candidates,
                error="LLM comparison failed for all candidates.",
            )

        print(
            f"\n  ✓ Best match: {best['candidate_document']} "
            f"(LLM score: {best['llm_similarity_score']})"
        )

        return BestMatchResult(
            success=True,
            input_document=document_name,
            cluster_location=location,
            candidates=candidates,
            best_match={
                "document_name": best["candidate_document"],
                "document_id": best["candidate_document_id"],
                "vector_similarity_score": best["vector_similarity_score"],
                "llm_similarity_score": best["llm_similarity_score"],
            },
            comparison_details=best["comparison"],
        )

    # ── Embed helper ─────────────────────────────────────────────────────────

    def _embed_text(self, text: str) -> List[float]:
        """Generate dense embedding using Gemini."""
        if not text or not text.strip():
            return [0.0] * EMBEDDING_DIM

        text = text[:8000]
        response = self.gemini_client.models.embed_content(
            model=EMBEDDING_MODEL, contents=text
        )
        return response.embeddings[0].values


# ── Convenience Function ──────────────────────────────────────────────────────

def find_best_match(json_path: str | Path) -> BestMatchResult:
    """
    One-liner: find the most similar document in the cluster system (DB-backed).

    Args:
        json_path: Path to the SCOPE JSON to search for.

    Returns:
        BestMatchResult with the best-matching document and comparison details.
    """
    searcher = ClusterSearcherDB()
    if not searcher.initialize():
        return BestMatchResult(
            success=False,
            input_document="",
            error="Failed to initialize searcher",
        )
    try:
        return searcher.search(json_path)
    finally:
        searcher.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Find the most similar document in the cluster system (DB-backed)"
    )
    parser.add_argument("json_path", type=str, help="Path to the SCOPE JSON file")

    args = parser.parse_args()

    result = find_best_match(json_path=args.json_path)

    print(f"\n{'=' * 60}")
    print("SEARCH RESULT")
    print(f"{'=' * 60}")

    if result.success:
        print(f"✅ Best Match Found")
        print(f"   Input        : {result.input_document}")
        print(f"   Cluster      : {result.cluster_location.domain} / {result.cluster_location.category}")
        print(f"   Best Match   : {result.best_match['document_name']}")
        print(f"   Vector Score : {result.best_match['vector_similarity_score']}")
        print(f"   LLM Score    : {result.best_match['llm_similarity_score']}")

        if result.comparison_details:
            try:
                from llm_scope_comparator import print_report
                print_report(result.comparison_details)
            except ImportError:
                print("  (llm_scope_comparator not available for detailed report)")
    else:
        print(f"❌ Failed: {result.error}")
        if result.cluster_location:
            print(
                f"   Searched in: {result.cluster_location.domain} "
                f"/ {result.cluster_location.category}"
            )
        sys.exit(1)
