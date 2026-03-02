"""
Scope Comparator Module
========================
Compares the **scope_vectors → activities** lists of two tenders and
returns a hybrid similarity score that combines:

  • **Gemini Embedding similarity (50 %)** — cosine similarity between the
    mean-pooled dense embedding vectors of each activity list.
  • **BM25 lexical similarity (50 %)** — BM25-based retrieval score that
    captures exact / partial keyword overlap between the two lists.

Input format (per tender):

    {
      "scope_vectors": {
        "activities": [
          "lux_level_study",
          "lighting_design",
          ...
        ]
      }
    }

Public API
----------
    compare_scope(tender_1, tender_2) → dict
    compare_scope_from_files(path_1, path_2) → dict

CLI::
    python scope_comparator.py              # uses built-in sample tenders
    python scope_comparator.py a.json b.json
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

EMBEDDING_MODEL: str = "models/gemini-embedding-001"
EMBEDDING_DIM: int = 3072

# Hybrid weights (must sum to 1.0)
WEIGHT_EMBEDDING: float = 0.50
WEIGHT_BM25: float = 0.50

# BM25 tuning parameters (standard defaults)
BM25_K1: float = 1.5
BM25_B: float = 0.75


# ──────────────────────────────────────────────────────────────────────
# Gemini client helper
# ──────────────────────────────────────────────────────────────────────

_gemini_configured: bool = False


def _configure_gemini() -> None:
    """Configure the google.generativeai SDK once."""
    global _gemini_configured
    if not _gemini_configured:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY environment variable is required.  "
                "Set it in your .env file or export it."
            )
        genai.configure(api_key=api_key)
        _gemini_configured = True


# ──────────────────────────────────────────────────────────────────────
# Text preprocessing
# ──────────────────────────────────────────────────────────────────────

def _activity_to_text(activity: str) -> str:
    """Convert an underscore-separated activity label to readable text.

    ``"lux_level_study"`` → ``"lux level study"``
    """
    return activity.strip().replace("_", " ").lower()


def _tokenize(text: str) -> List[str]:
    """Simple whitespace tokenizer for BM25 (already lowered & cleaned)."""
    return text.split()


# ──────────────────────────────────────────────────────────────────────
# 1.  Gemini Embedding Similarity
# ──────────────────────────────────────────────────────────────────────

def _embed_text(text: str) -> List[float]:
    """Generate a dense embedding vector for *text* via Gemini."""
    _configure_gemini()
    if not text or not text.strip():
        return [0.0] * EMBEDDING_DIM
    text = text[:8000]  # safety truncation
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
    )
    return result['embedding']


def _mean_pool(vectors: List[List[float]]) -> List[float]:
    """Element-wise mean of a list of equal-length vectors."""
    if not vectors:
        return [0.0] * EMBEDDING_DIM
    n = len(vectors)
    dim = len(vectors[0])
    pooled = [0.0] * dim
    for vec in vectors:
        for i in range(dim):
            pooled[i] += vec[i]
    return [v / n for v in pooled]


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    """Cosine similarity in [0, 1]."""
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return max(0.0, min(dot / (norm_a * norm_b), 1.0))


def embedding_similarity(
    activities_a: List[str],
    activities_b: List[str],
) -> Dict[str, Any]:
    """
    Compute cosine similarity between two activity lists using
    Gemini embeddings.

    Strategy:
      1. Embed every activity label individually.
      2. Mean-pool each list's embeddings into a single vector.
      3. Calculate cosine similarity of the two pooled vectors.
      4. Also compute pairwise best-match scores for the detail report.

    Returns dict with ``score`` (0-100) and ``details``.
    """
    texts_a = [_activity_to_text(a) for a in activities_a]
    texts_b = [_activity_to_text(b) for b in activities_b]

    print("  [Embedding] Generating embeddings for Tender 1 activities …")
    vecs_a = [_embed_text(t) for t in texts_a]
    print("  [Embedding] Generating embeddings for Tender 2 activities …")
    vecs_b = [_embed_text(t) for t in texts_b]

    # Mean-pooled cosine similarity
    pooled_a = _mean_pool(vecs_a)
    pooled_b = _mean_pool(vecs_b)
    pooled_cos = _cosine_similarity(pooled_a, pooled_b)

    # Pairwise best-match scores  (A→B matching)
    pairwise: List[Dict[str, Any]] = []
    matched_b_indices: set[int] = set()
    for i, va in enumerate(vecs_a):
        best_score = -1.0
        best_j = -1
        for j, vb in enumerate(vecs_b):
            if j in matched_b_indices:
                continue
            cos = _cosine_similarity(va, vb)
            if cos > best_score:
                best_score = cos
                best_j = j
        if best_j >= 0:
            matched_b_indices.add(best_j)
            pairwise.append({
                "activity_a": activities_a[i],
                "activity_b": activities_b[best_j],
                "cosine_similarity": round(best_score, 4),
            })
        else:
            pairwise.append({
                "activity_a": activities_a[i],
                "activity_b": None,
                "cosine_similarity": 0.0,
            })

    # Unmatched activities in B
    for j in range(len(activities_b)):
        if j not in matched_b_indices:
            pairwise.append({
                "activity_a": None,
                "activity_b": activities_b[j],
                "cosine_similarity": 0.0,
            })

    avg_pairwise = (
        sum(p["cosine_similarity"] for p in pairwise) / len(pairwise)
        if pairwise else 0.0
    )

    return {
        "score": round(pooled_cos * 100, 2),
        "pooled_cosine": round(pooled_cos, 4),
        "avg_pairwise_cosine": round(avg_pairwise, 4),
        "pairwise_matches": pairwise,
    }


# ──────────────────────────────────────────────────────────────────────
# 2.  BM25 Lexical Similarity
# ──────────────────────────────────────────────────────────────────────

class _BM25:
    """
    Minimal BM25 implementation for comparing two short document lists.

    The *corpus* is the list of activities from Tender B (each activity
    is treated as a separate short document).  Each activity from
    Tender A is treated as a *query* against this corpus.
    """

    def __init__(self, corpus_texts: List[str], k1: float = BM25_K1, b: float = BM25_B):
        self.k1 = k1
        self.b = b
        self.corpus: List[List[str]] = [_tokenize(t) for t in corpus_texts]
        self.N = len(self.corpus)
        self.avgdl = (
            sum(len(doc) for doc in self.corpus) / self.N if self.N else 1.0
        )
        # Document frequency per term
        self.df: Dict[str, int] = Counter()
        for doc in self.corpus:
            for term in set(doc):
                self.df[term] += 1

    def _idf(self, term: str) -> float:
        """Inverse Document Frequency (with smoothing)."""
        n_t = self.df.get(term, 0)
        return math.log((self.N - n_t + 0.5) / (n_t + 0.5) + 1.0)

    def score_query(self, query_text: str) -> List[float]:
        """Return BM25 scores of *query_text* against every corpus document."""
        query_tokens = _tokenize(query_text)
        scores: List[float] = []
        for doc in self.corpus:
            tf_map: Dict[str, int] = Counter(doc)
            dl = len(doc)
            s = 0.0
            for qt in query_tokens:
                tf = tf_map.get(qt, 0)
                idf = self._idf(qt)
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                s += idf * numerator / denominator
            scores.append(s)
        return scores

    def best_match_score(self, query_text: str) -> float:
        """Highest BM25 score for a single query across the corpus."""
        scores = self.score_query(query_text)
        return max(scores) if scores else 0.0


def bm25_similarity(
    activities_a: List[str],
    activities_b: List[str],
) -> Dict[str, Any]:
    """
    Compute BM25-based similarity between two activity lists.

    Strategy:
      1. Build a BM25 index from Tender B's activities.
      2. Query each of Tender A's activities against the index.
      3. For each query, take the best-match BM25 score.
      4. Normalise by the *perfect self-match* ceiling so the final
         score lives in [0, 100].

    Returns dict with ``score`` (0-100) and ``details``.
    """
    print("  [BM25] Computing lexical similarity …")

    texts_a = [_activity_to_text(a) for a in activities_a]
    texts_b = [_activity_to_text(b) for b in activities_b]

    if not texts_a or not texts_b:
        return {"score": 0.0, "details": [], "normalisation_ceiling": 0.0}

    # Index Tender B
    bm25 = _BM25(texts_b)

    # Also build a self-index (B→B) to find the theoretical ceiling
    bm25_self = _BM25(texts_b)
    ceiling = sum(bm25_self.best_match_score(t) for t in texts_b)

    query_details: List[Dict[str, Any]] = []
    raw_total = 0.0

    for i, qt in enumerate(texts_a):
        scores = bm25.score_query(qt)
        best_idx = int(max(range(len(scores)), key=lambda j: scores[j]))
        best_score = scores[best_idx]
        raw_total += best_score
        query_details.append({
            "activity_a": activities_a[i],
            "best_match_b": activities_b[best_idx],
            "bm25_score": round(best_score, 4),
        })

    # -- Symmetric: also query B against A index
    bm25_rev = _BM25(texts_a)
    ceiling_rev = sum(bm25_rev.best_match_score(t) for t in texts_a)
    raw_total_rev = 0.0
    for qt in texts_b:
        raw_total_rev += bm25_rev.best_match_score(qt)

    # Average of both directions for symmetry
    if ceiling > 0 and ceiling_rev > 0:
        norm_ab = raw_total / ceiling
        norm_ba = raw_total_rev / ceiling_rev
        normalised = (norm_ab + norm_ba) / 2
    elif ceiling > 0:
        normalised = raw_total / ceiling
    elif ceiling_rev > 0:
        normalised = raw_total_rev / ceiling_rev
    else:
        normalised = 0.0

    score = min(normalised * 100, 100.0)

    return {
        "score": round(score, 2),
        "raw_score_ab": round(raw_total, 4),
        "raw_score_ba": round(raw_total_rev, 4),
        "ceiling_ab": round(ceiling, 4),
        "ceiling_ba": round(ceiling_rev, 4),
        "query_details": query_details,
    }


# ──────────────────────────────────────────────────────────────────────
# 3.  Hybrid Comparator
# ──────────────────────────────────────────────────────────────────────

def compare_scope(
    tender_1: Dict[str, Any],
    tender_2: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare the scope (activities) of two tenders.

    Each tender must contain:
        ``{ "scope_vectors": { "activities": [...] } }``

    Returns a JSON-serialisable dict with:
      - overall_similarity (0-100)
      - embedding_score    (0-100)
      - bm25_score         (0-100)
      - weights used
      - detailed breakdowns
    """
    activities_1 = (
        tender_1.get("scope_vectors", {}).get("activities", [])
    )
    activities_2 = (
        tender_2.get("scope_vectors", {}).get("activities", [])
    )

    if not activities_1 and not activities_2:
        return {
            "overall_similarity": 100.0,
            "embedding_score": 100.0,
            "bm25_score": 100.0,
            "weights": {"embedding": WEIGHT_EMBEDDING, "bm25": WEIGHT_BM25},
            "tender_1_activity_count": 0,
            "tender_2_activity_count": 0,
            "embedding_details": {},
            "bm25_details": {},
            "note": "Both tenders have empty activity lists — treated as identical.",
        }

    if not activities_1 or not activities_2:
        return {
            "overall_similarity": 0.0,
            "embedding_score": 0.0,
            "bm25_score": 0.0,
            "weights": {"embedding": WEIGHT_EMBEDDING, "bm25": WEIGHT_BM25},
            "tender_1_activity_count": len(activities_1),
            "tender_2_activity_count": len(activities_2),
            "embedding_details": {},
            "bm25_details": {},
            "note": "One tender has an empty activity list — 0 similarity.",
        }

    print(f"\nTender 1 activities ({len(activities_1)}): {activities_1}")
    print(f"Tender 2 activities ({len(activities_2)}): {activities_2}\n")

    # ── Embedding score ───────────────────────────────────────────────
    emb_result = embedding_similarity(activities_1, activities_2)
    emb_score = emb_result["score"]

    # ── BM25 score ────────────────────────────────────────────────────
    bm25_result = bm25_similarity(activities_1, activities_2)
    bm25_score = bm25_result["score"]

    # ── Hybrid ────────────────────────────────────────────────────────
    overall = WEIGHT_EMBEDDING * emb_score + WEIGHT_BM25 * bm25_score

    return {
        "overall_similarity": round(overall, 2),
        "embedding_score": emb_score,
        "bm25_score": bm25_score,
        "weights": {
            "embedding": WEIGHT_EMBEDDING,
            "bm25": WEIGHT_BM25,
        },
        "tender_1_activity_count": len(activities_1),
        "tender_2_activity_count": len(activities_2),
        "embedding_details": emb_result,
        "bm25_details": bm25_result,
    }


def compare_scope_from_files(
    path_1: str | Path,
    path_2: str | Path,
) -> Dict[str, Any]:
    """Load two JSON files and compare their scope activities."""
    data_1 = json.loads(Path(path_1).read_text(encoding="utf-8"))
    data_2 = json.loads(Path(path_2).read_text(encoding="utf-8"))

    # Support both top-level scope_vectors and nested under SCOPE
    scope_1 = data_1.get("SCOPE", data_1)
    scope_2 = data_2.get("SCOPE", data_2)

    return compare_scope(scope_1, scope_2)


# ──────────────────────────────────────────────────────────────────────
# Sample tenders  (edit to test different scenarios)
# ──────────────────────────────────────────────────────────────────────

TENDER_1 = {
    "scope_vectors": {
        "activities": [
            "lux_level_study",
            "lighting_design",
            "site_visit",
            "report_submission",
            "manufacturing_of_led_fixtures",
            "supply_of_led_lights",
            "installation_support",
            "commissioning_support",
            "material_approval",
            "certification_submission",
            "warranty_replacement",
        ]
    }
}

TENDER_2 =  {
    "scope_vectors": {
        "activities": [
            "topographical_survey",
            "geotechnical_investigation",
            "soil_testing",
            "structural_analysis",
            "foundation_design",
            "stormwater_drainage_planning",
            "traffic_impact_assessment",
            "environmental_clearance_processing",
            "utility_mapping",
            "as_built_drawing_preparation",
            "quality_audit_inspection"
        ]
    }
}

# ──────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────

def _print_report(result: Dict[str, Any]) -> None:
    """Pretty-print the comparison report to stdout."""
    print("\n" + "=" * 65)
    print(f"  OVERALL SCOPE SIMILARITY SCORE:  {result['overall_similarity']} / 100")
    print("=" * 65)

    print(f"\n  Embedding Score (weight {result['weights']['embedding']:.0%}):  "
          f"{result['embedding_score']} / 100")
    print(f"  BM25 Score      (weight {result['weights']['bm25']:.0%}):  "
          f"{result['bm25_score']} / 100")

    print(f"\n  Tender 1 activities: {result['tender_1_activity_count']}")
    print(f"  Tender 2 activities: {result['tender_2_activity_count']}")

    # Embedding pairwise matches
    emb = result.get("embedding_details", {})
    if emb.get("pairwise_matches"):
        print("\n--- Embedding Pairwise Best-Matches ---")
        for m in emb["pairwise_matches"]:
            a = m["activity_a"] or "(unmatched)"
            b = m["activity_b"] or "(unmatched)"
            print(f"  {a:<40s}  ↔  {b:<40s}  cos={m['cosine_similarity']:.4f}")

    # BM25 query details
    bm25 = result.get("bm25_details", {})
    if bm25.get("query_details"):
        print("\n--- BM25 Query Best-Matches (A → B) ---")
        for d in bm25["query_details"]:
            print(f"  {d['activity_a']:<40s}  →  {d['best_match_b']:<40s}  "
                  f"bm25={d['bm25_score']:.4f}")

    if result.get("note"):
        print(f"\n  Note: {result['note']}")

    print()


if __name__ == "__main__":
    if len(sys.argv) == 3:
        # Two JSON file paths provided
        result = compare_scope_from_files(sys.argv[1], sys.argv[2])
    else:
        # Use built-in sample tenders
        result = compare_scope(TENDER_1, TENDER_2)

    _print_report(result)

    # Also dump full JSON report
    print("--- Full JSON Report ---")
    print(json.dumps(result, indent=2))
