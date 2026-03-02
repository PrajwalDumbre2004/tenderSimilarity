"""
Compliance Comparator Module
==============================
Compares the **compliance** sections of two tenders and returns a hybrid
similarity score that combines:

  • **Gemini Embedding similarity (50 %)** — cosine similarity between the
    mean-pooled dense embedding vectors of each compliance statement list.
  • **BM25 lexical similarity (50 %)** — BM25-based retrieval score that
    captures exact / partial keyword overlap between the two lists.

Comparison is done **category-wise**:
  - **strict** vs **strict**   (weight 70 %)
  - **relaxed** vs **relaxed** (weight 30 %)

Input format (per tender):

    {
      "compliance": {
        "strict": [
          "Comply with all applicable labour laws …",
          …
        ],
        "relaxed": [
          "Bidders should study the bid thoroughly …",
          …
        ]
      }
    }

Public API
----------
    compare_compliance(tender_1, tender_2) → dict
    compare_compliance_from_files(path_1, path_2) → dict

CLI::
    python compliance_comparator.py              # uses built-in samples
    python compliance_comparator.py a.json b.json
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

from dotenv import load_dotenv
import google.generativeai as genai

load_dotenv()

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

EMBEDDING_MODEL: str = "models/gemini-embedding-001"
EMBEDDING_DIM: int = 3072

# Hybrid weights for embedding vs BM25 (must sum to 1.0)
WEIGHT_EMBEDDING: float = 0.50
WEIGHT_BM25: float = 0.50

# Category weights (must sum to 1.0)
WEIGHT_STRICT: float = 0.70
WEIGHT_RELAXED: float = 0.30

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

def _clean_statement(text: str) -> str:
    """Lowercase and strip a compliance statement for comparison."""
    return text.strip().lower()


def _tokenize(text: str) -> List[str]:
    """Simple whitespace tokenizer for BM25."""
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
    return result["embedding"]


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
    statements_a: List[str],
    statements_b: List[str],
    label: str = "",
) -> Dict[str, Any]:
    """
    Compute cosine similarity between two compliance statement lists
    using Gemini embeddings.

    Strategy:
      1. Embed every statement individually.
      2. Mean-pool each list's embeddings into a single vector.
      3. Calculate cosine similarity of the two pooled vectors.
      4. Also compute pairwise best-match scores for the detail report.

    Returns dict with ``score`` (0-100) and ``details``.
    """
    texts_a = [_clean_statement(s) for s in statements_a]
    texts_b = [_clean_statement(s) for s in statements_b]

    print(f"  [Embedding{label}] Generating embeddings for Tender 1 statements …")
    vecs_a = [_embed_text(t) for t in texts_a]
    print(f"  [Embedding{label}] Generating embeddings for Tender 2 statements …")
    vecs_b = [_embed_text(t) for t in texts_b]

    # Mean-pooled cosine similarity
    pooled_a = _mean_pool(vecs_a)
    pooled_b = _mean_pool(vecs_b)
    pooled_cos = _cosine_similarity(pooled_a, pooled_b)

    # Pairwise best-match scores (A→B matching)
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
                "statement_a": statements_a[i],
                "statement_b": statements_b[best_j],
                "cosine_similarity": round(best_score, 4),
            })
        else:
            pairwise.append({
                "statement_a": statements_a[i],
                "statement_b": None,
                "cosine_similarity": 0.0,
            })

    # Unmatched statements in B
    for j in range(len(statements_b)):
        if j not in matched_b_indices:
            pairwise.append({
                "statement_a": None,
                "statement_b": statements_b[j],
                "cosine_similarity": 0.0,
            })

    avg_pairwise = (
        sum(p["cosine_similarity"] for p in pairwise) / len(pairwise)
        if pairwise
        else 0.0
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

    The *corpus* is the list of compliance statements from Tender B (each
    statement is treated as a separate short document).  Each statement
    from Tender A is treated as a *query* against this corpus.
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
    statements_a: List[str],
    statements_b: List[str],
    label: str = "",
) -> Dict[str, Any]:
    """
    Compute BM25-based similarity between two compliance statement lists.

    Strategy:
      1. Build a BM25 index from Tender B's statements.
      2. Query each of Tender A's statements against the index.
      3. For each query, take the best-match BM25 score.
      4. Normalise by the *perfect self-match* ceiling so the final
         score lives in [0, 100].

    Returns dict with ``score`` (0-100) and ``details``.
    """
    print(f"  [BM25{label}] Computing lexical similarity …")

    texts_a = [_clean_statement(s) for s in statements_a]
    texts_b = [_clean_statement(s) for s in statements_b]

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
            "statement_a": statements_a[i],
            "best_match_b": statements_b[best_idx],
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
# 3.  Single-category hybrid comparator
# ──────────────────────────────────────────────────────────────────────

def _compare_category(
    statements_a: List[str],
    statements_b: List[str],
    category_label: str,
) -> Dict[str, Any]:
    """
    Compare one compliance category (strict or relaxed) using the
    embedding + BM25 hybrid approach.

    Returns a dict with overall score (0-100) and breakdowns.
    """
    if not statements_a and not statements_b:
        return {
            "category_score": 100.0,
            "embedding_score": 100.0,
            "bm25_score": 100.0,
            "tender_1_count": 0,
            "tender_2_count": 0,
            "embedding_details": {},
            "bm25_details": {},
            "note": f"Both tenders have empty {category_label} lists — treated as identical.",
        }

    if not statements_a or not statements_b:
        return {
            "category_score": 0.0,
            "embedding_score": 0.0,
            "bm25_score": 0.0,
            "tender_1_count": len(statements_a),
            "tender_2_count": len(statements_b),
            "embedding_details": {},
            "bm25_details": {},
            "note": f"One tender has an empty {category_label} list — 0 similarity.",
        }

    tag = f" {category_label}"

    # ── Embedding score ───────────────────────────────────────────────
    emb_result = embedding_similarity(statements_a, statements_b, label=tag)
    emb_score = emb_result["score"]

    # ── BM25 score ────────────────────────────────────────────────────
    bm25_result = bm25_similarity(statements_a, statements_b, label=tag)
    bm25_score_val = bm25_result["score"]

    # ── Hybrid ────────────────────────────────────────────────────────
    category_score = WEIGHT_EMBEDDING * emb_score + WEIGHT_BM25 * bm25_score_val

    return {
        "category_score": round(category_score, 2),
        "embedding_score": emb_score,
        "bm25_score": bm25_score_val,
        "tender_1_count": len(statements_a),
        "tender_2_count": len(statements_b),
        "embedding_details": emb_result,
        "bm25_details": bm25_result,
    }


# ──────────────────────────────────────────────────────────────────────
# 4.  Main Compliance Comparator
# ──────────────────────────────────────────────────────────────────────

def compare_compliance(
    tender_1: Dict[str, Any],
    tender_2: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compare the compliance sections of two tenders.

    Each tender must contain:
        ``{ "compliance": { "strict": [...], "relaxed": [...] } }``

    Comparison:
      - strict  vs strict   (weight 70 %)
      - relaxed vs relaxed  (weight 30 %)

    Returns a JSON-serialisable dict with:
      - overall_similarity (0-100)
      - strict_score       (0-100)
      - relaxed_score      (0-100)
      - category weights used
      - detailed breakdowns per category
    """
    compliance_1 = tender_1.get("compliance", {})
    compliance_2 = tender_2.get("compliance", {})

    strict_1 = compliance_1.get("strict", [])
    strict_2 = compliance_2.get("strict", [])
    relaxed_1 = compliance_1.get("relaxed", [])
    relaxed_2 = compliance_2.get("relaxed", [])

    print(f"\n  Tender 1 — strict: {len(strict_1)}, relaxed: {len(relaxed_1)}")
    print(f"  Tender 2 — strict: {len(strict_2)}, relaxed: {len(relaxed_2)}\n")

    # ── Compare strict vs strict ──────────────────────────────────────
    print("  ── Comparing STRICT compliance ──")
    strict_result = _compare_category(strict_1, strict_2, "strict")

    # ── Compare relaxed vs relaxed ────────────────────────────────────
    print("\n  ── Comparing RELAXED compliance ──")
    relaxed_result = _compare_category(relaxed_1, relaxed_2, "relaxed")

    # ── Weighted overall score ────────────────────────────────────────
    strict_score = strict_result["category_score"]
    relaxed_score = relaxed_result["category_score"]
    overall = WEIGHT_STRICT * strict_score + WEIGHT_RELAXED * relaxed_score

    return {
        "overall_similarity": round(overall, 2),
        "strict_score": strict_score,
        "relaxed_score": relaxed_score,
        "weights": {
            "strict": WEIGHT_STRICT,
            "relaxed": WEIGHT_RELAXED,
            "embedding": WEIGHT_EMBEDDING,
            "bm25": WEIGHT_BM25,
        },
        "strict_details": strict_result,
        "relaxed_details": relaxed_result,
    }


def compare_compliance_from_files(
    path_1: str | Path,
    path_2: str | Path,
) -> Dict[str, Any]:
    """Load two JSON files and compare their compliance sections."""
    data_1 = json.loads(Path(path_1).read_text(encoding="utf-8"))
    data_2 = json.loads(Path(path_2).read_text(encoding="utf-8"))

    # Support both top-level compliance and nested under a wrapper key
    comp_1 = data_1.get("compliance", data_1)
    comp_2 = data_2.get("compliance", data_2)

    return compare_compliance(comp_1, comp_2)


# ──────────────────────────────────────────────────────────────────────
# Sample tenders  (edit to test different scenarios)
# ──────────────────────────────────────────────────────────────────────

TENDER_1 = {
    "compliance": {
        "strict": [
            "Comply with all applicable laws, acts, and rules, including all Labour Laws.",
            "If from a country sharing a land border with India, be registered with the Competent Authority.",
            "Submit compliance of BoQ specifications and supporting documents.",
            "Comply with the Public Procurement Policy for Micro and Small Enterprises Order, 2012.",
        ],
        "relaxed": [
            "Bidders should study and understand the bid thoroughly before submitting their quote.",
        ],
    }
}

TENDER_2 = {
    "compliance": {
        "strict": [
            "Comply with all applicable labour laws and statutory requirements.",
            "Bidders from countries sharing a land border must be registered with Competent Authority.",
            "Submit all BoQ specification compliance documents.",
            "Follow Public Procurement Policy for MSEs Order 2012.",
            "Obtain environmental clearance from pollution control board.",
        ],
        "relaxed": [
            "Bidders should review all tender documents before bidding.",
            "Preferably submit ISO 14001 environmental management certification.",
        ],
    }
}


# ──────────────────────────────────────────────────────────────────────
# CLI entry-point
# ──────────────────────────────────────────────────────────────────────

def _print_report(result: Dict[str, Any]) -> None:
    """Pretty-print the compliance comparison report to stdout."""
    print("\n" + "=" * 65)
    print(f"  OVERALL COMPLIANCE SIMILARITY SCORE:  {result['overall_similarity']} / 100")
    print("=" * 65)

    w = result["weights"]
    print(f"\n  Strict  Score (weight {w['strict']:.0%}):  {result['strict_score']} / 100")
    print(f"  Relaxed Score (weight {w['relaxed']:.0%}):  {result['relaxed_score']} / 100")
    print(f"  Hybrid weights — Embedding: {w['embedding']:.0%}, BM25: {w['bm25']:.0%}")

    for category in ("strict", "relaxed"):
        details = result.get(f"{category}_details", {})
        print(f"\n  --- {category.upper()} ---")
        print(f"    Tender 1 statements: {details.get('tender_1_count', '?')}")
        print(f"    Tender 2 statements: {details.get('tender_2_count', '?')}")
        print(f"    Embedding Score: {details.get('embedding_score', 'N/A')}")
        print(f"    BM25 Score:      {details.get('bm25_score', 'N/A')}")

        if details.get("note"):
            print(f"    Note: {details['note']}")

        # Embedding pairwise matches
        emb = details.get("embedding_details", {})
        if emb.get("pairwise_matches"):
            print(f"\n    Embedding Pairwise Best-Matches ({category}):")
            for m in emb["pairwise_matches"]:
                a = (m["statement_a"] or "(unmatched)")[:60]
                b = (m["statement_b"] or "(unmatched)")[:60]
                print(f"      {a:<62s}  ↔  {b:<62s}  cos={m['cosine_similarity']:.4f}")

        # BM25 query details
        bm25 = details.get("bm25_details", {})
        if bm25.get("query_details"):
            print(f"\n    BM25 Query Best-Matches ({category}, A → B):")
            for d in bm25["query_details"]:
                a = d["statement_a"][:60]
                b = d["best_match_b"][:60]
                print(f"      {a:<62s}  →  {b:<62s}  bm25={d['bm25_score']:.4f}")

    print()


if __name__ == "__main__":
    if len(sys.argv) == 3:
        # Two JSON file paths provided
        result = compare_compliance_from_files(sys.argv[1], sys.argv[2])
    else:
        # Use built-in sample tenders
        result = compare_compliance(TENDER_1, TENDER_2)

    _print_report(result)

    # Also dump full JSON report
    print("--- Full JSON Report ---")
    print(json.dumps(result, indent=2))
