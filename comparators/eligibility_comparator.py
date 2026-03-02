"""
Eligibility Criteria Comparator
================================
Compares eligibility criteria between two tenders using deterministic,
field-level comparison with type-aware scoring.

Techniques used:
  - Numeric fields:  ratio similarity  →  min(a,b) / max(a,b) × 100
  - Boolean fields:  exact match       →  100 or 0
  - String fields:   exact match (case-insensitive), 100 or 0
  - List fields:     Jaccard similarity with optional fuzzy element matching
  - Nested objects:  decompose → compare sub-fields → average
"""

from __future__ import annotations
import json
from difflib import SequenceMatcher
from typing import Any

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

# Weights per top-level category (must sum to 1.0)
CATEGORY_WEIGHTS: dict[str, float] = {
    "financial": 0.20,
    "technical": 0.20,
    "legal": 0.10,
    "experience": 0.20,
    "certifications": 0.15,
    "geographic": 0.15,
}

# Threshold above which two list items are considered a fuzzy match (0-1)
FUZZY_MATCH_THRESHOLD: float = 0.80

# Approximate exchange rates TO INR (1 unit of currency = X INR)
# Update these rates as needed; used to normalise financial amounts.
CURRENCY_TO_INR: dict[str, float] = {
    "INR": 1.0,
    "USD": 83.0,
    "EUR": 90.0,
    "GBP": 105.0,
    "JPY": 0.56,
    "AUD": 54.0,
    "CAD": 61.0,
    "SGD": 62.0,
    "AED": 22.6,
    "CNY": 11.5,
}


# ──────────────────────────────────────────────────────────────────────
# Primitive comparators
# ──────────────────────────────────────────────────────────────────────

def numeric_similarity(a: float | int | None, b: float | int | None) -> float:
    """Return ratio-based similarity in [0, 100]. None is treated as 0."""
    if a is None and b is None:
        return 100.0
    a = a if a is not None else 0
    b = b if b is not None else 0
    if a == 0 and b == 0:
        return 100.0
    if a == 0 or b == 0:
        return 0.0
    return (min(a, b) / max(a, b)) * 100


def boolean_similarity(a: bool | None, b: bool | None) -> float:
    """Exact match: 100 or 0. Two Nones are considered equal."""
    if a is None and b is None:
        return 100.0
    if a is None or b is None:
        return 0.0
    return 100.0 if a == b else 0.0


def string_similarity(a: str | None, b: str | None) -> float:
    """Case-insensitive exact match: 100 or 0. Two Nones are equal."""
    if a is None and b is None:
        return 100.0
    if a is None or b is None:
        return 0.0
    return 100.0 if a.strip().lower() == b.strip().lower() else 0.0


def fuzzy_string_similarity(a: str | None, b: str | None) -> float:
    """Return similarity ratio in [0, 1] using SequenceMatcher."""
    if a is None and b is None:
        return 1.0
    if a is None or b is None:
        return 0.0
    return SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def jaccard_similarity_fuzzy(list_a: list[str], list_b: list[str]) -> float:
    """
    Jaccard-like similarity for two lists of strings.
    Uses fuzzy matching: an element in A is 'matched' to an element in B
    if their fuzzy similarity >= FUZZY_MATCH_THRESHOLD.

    Returns score in [0, 100].
    """
    list_a = list_a if list_a is not None else []
    list_b = list_b if list_b is not None else []
    if not list_a and not list_b:
        return 100.0
    if not list_a or not list_b:
        return 0.0

    norm_a = [s.strip().lower() for s in list_a if s is not None]
    norm_b = [s.strip().lower() for s in list_b if s is not None]

    matched_b: set[int] = set()
    match_count = 0

    for item_a in norm_a:
        best_score = 0.0
        best_idx = -1
        for idx_b, item_b in enumerate(norm_b):
            if idx_b in matched_b:
                continue
            score = fuzzy_string_similarity(item_a, item_b)
            if score > best_score:
                best_score = score
                best_idx = idx_b
        if best_score >= FUZZY_MATCH_THRESHOLD and best_idx != -1:
            matched_b.add(best_idx)
            match_count += 1

    union_size = len(norm_a) + len(norm_b) - match_count
    if union_size == 0:
        return 100.0
    return (match_count / union_size) * 100


# ──────────────────────────────────────────────────────────────────────
# Category-level comparators
# ──────────────────────────────────────────────────────────────────────

def _to_inr(amount: float | int | None, currency: str | None) -> float | None:
    """Convert an amount to INR.  Returns None if the currency is unknown."""
    if amount is None or currency is None:
        return None
    rate = CURRENCY_TO_INR.get(currency.strip().upper())
    if rate is None:
        return None
    return amount * rate


def compare_financial(a: dict, b: dict) -> tuple[float, dict]:
    """Compare financial eligibility criteria.

    Amounts are normalised to INR before comparison so that
    tenders in different currencies can still be compared.
    """
    field_scores: dict[str, float] = {}

    # --- min_turnover (nested: amount + currency) ---
    turnover_a = a.get("min_turnover", {})
    turnover_b = b.get("min_turnover", {})

    curr_a = turnover_a.get("currency") or ""
    curr_b = turnover_b.get("currency") or ""

    amt_a_inr = _to_inr(turnover_a.get("amount"), curr_a or None)
    amt_b_inr = _to_inr(turnover_b.get("amount"), curr_b or None)

    if amt_a_inr is not None and amt_b_inr is not None:
        field_scores["min_turnover.amount (INR)"] = numeric_similarity(amt_a_inr, amt_b_inr)
    else:
        # Unknown currency — cannot normalise, fall back to 0
        unknown = [c for c, v in [(curr_a, amt_a_inr), (curr_b, amt_b_inr)] if v is None]
        print(f"  ⚠  Unknown currency {unknown} — turnover comparison skipped")
        field_scores["min_turnover.amount (INR)"] = 0.0

    # Currency-match bonus: same currency scores 100, different scores 50
    # (because we already normalise amounts, different-currency isn't a
    #  total mismatch, but same-currency is still preferable)
    field_scores["min_turnover.currency"] = string_similarity(curr_a, curr_b)

    # --- min_net_worth ---
    nw_a = a.get("min_net_worth", 0)
    nw_b = b.get("min_net_worth", 0)
    field_scores["min_net_worth"] = numeric_similarity(nw_a, nw_b)

    avg_score = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    return avg_score, field_scores


def compare_technical(a: dict, b: dict) -> tuple[float, dict]:
    """Compare technical eligibility criteria."""
    field_scores: dict[str, float] = {}

    # min_years_experience
    field_scores["min_years_experience"] = numeric_similarity(
        a.get("min_years_experience", 0),
        b.get("min_years_experience", 0),
    )

    # required_equipment (list)
    field_scores["required_equipment"] = jaccard_similarity_fuzzy(
        a.get("required_equipment", []),
        b.get("required_equipment", []),
    )

    # min_team_size
    field_scores["min_team_size"] = numeric_similarity(
        a.get("min_team_size", 0),
        b.get("min_team_size", 0),
    )

    avg_score = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    return avg_score, field_scores


def _normalise_entity_type(val: Any) -> str:
    """Convert entity_type to a single string (may be str or list)."""
    if val is None:
        return ""
    if isinstance(val, list):
        return ", ".join(str(v) for v in val if v is not None)
    return str(val)


def compare_legal(a: dict, b: dict) -> tuple[float, dict]:
    """Compare legal eligibility criteria."""
    field_scores: dict[str, float] = {}

    entity_a = _normalise_entity_type(a.get("entity_type"))
    entity_b = _normalise_entity_type(b.get("entity_type"))
    field_scores["entity_type"] = fuzzy_string_similarity(entity_a, entity_b) * 100

    field_scores["no_outstanding_lawsuits"] = boolean_similarity(
        a.get("no_outstanding_lawsuits"),
        b.get("no_outstanding_lawsuits"),
    )

    avg_score = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    return avg_score, field_scores


def compare_experience(a: dict, b: dict) -> tuple[float, dict]:
    """Compare experience eligibility criteria."""
    field_scores: dict[str, float] = {}

    field_scores["projects_completed"] = numeric_similarity(
        a.get("projects_completed", 0),
        b.get("projects_completed", 0),
    )

    field_scores["relevant_projects"] = jaccard_similarity_fuzzy(
        a.get("relevant_projects", []),
        b.get("relevant_projects", []),
    )

    avg_score = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    return avg_score, field_scores


def compare_certifications(a: list, b: list) -> tuple[float, dict]:
    """Compare certifications (top-level list)."""
    score = jaccard_similarity_fuzzy(a if a else [], b if b else [])
    return score, {"certifications": score}


def compare_geographic(a: dict, b: dict) -> tuple[float, dict]:
    """Compare geographic eligibility criteria."""
    field_scores: dict[str, float] = {}

    field_scores["allowed_countries"] = jaccard_similarity_fuzzy(
        a.get("allowed_countries", []),
        b.get("allowed_countries", []),
    )

    field_scores["project_location"] = string_similarity(
        a.get("project_location", ""),
        b.get("project_location", ""),
    )

    avg_score = sum(field_scores.values()) / len(field_scores) if field_scores else 0.0
    return avg_score, field_scores


# ──────────────────────────────────────────────────────────────────────
# Main comparison engine
# ──────────────────────────────────────────────────────────────────────

CATEGORY_COMPARATORS = {
    "financial": compare_financial,
    "technical": compare_technical,
    "legal": compare_legal,
    "experience": compare_experience,
    "certifications": compare_certifications,
    "geographic": compare_geographic,
}


def compare_eligibility(tender_1: dict, tender_2: dict) -> dict[str, Any]:
    """
    Compare two tender eligibility criteria JSONs.

    Parameters
    ----------
    tender_1, tender_2 : dict
        Each must contain an "eligibilityCriteria" key.

    Returns
    -------
    dict with:
        - overall_similarity : float (0-100)
        - category_scores    : {category: score}
        - field_details      : {category: {field: score}}
        - weights_used       : {category: weight}
    """
    ec1 = tender_1.get("eligibilityCriteria", {})
    ec2 = tender_2.get("eligibilityCriteria", {})

    category_scores: dict[str, float] = {}
    field_details: dict[str, dict] = {}
    active_weights: dict[str, float] = {}

    for category, comparator in CATEGORY_COMPARATORS.items():
        data_1 = ec1.get(category)
        data_2 = ec2.get(category)

        # If both tenders lack the category, skip it
        if data_1 is None and data_2 is None:
            continue

        # If one tender lacks the category entirely → 0 similarity
        if data_1 is None or data_2 is None:
            category_scores[category] = 0.0
            field_details[category] = {"_note": "category missing in one tender"}
            active_weights[category] = CATEGORY_WEIGHTS.get(category, 0)
            continue

        score, details = comparator(data_1, data_2)
        category_scores[category] = round(score, 2)
        field_details[category] = {k: round(v, 2) for k, v in details.items()}
        active_weights[category] = CATEGORY_WEIGHTS.get(category, 0)

    # Normalise weights to sum to 1.0 (handles missing categories)
    total_weight = sum(active_weights.values())
    if total_weight == 0:
        overall = 0.0
    else:
        overall = sum(
            (active_weights[cat] / total_weight) * category_scores[cat]
            for cat in category_scores
        )

    return {
        "overall_similarity": round(overall, 2),
        "category_scores": category_scores,
        "field_details": field_details,
        "weights_used": {k: round(v / total_weight, 3) if total_weight else 0 for k, v in active_weights.items()},
    }


# ──────────────────────────────────────────────────────────────────────
# Sample tender inputs  (edit these to test different scenarios)
# ──────────────────────────────────────────────────────────────────────

TENDER_1 = {
  "eligibilityCriteria": {
    "financial": {
      "min_turnover": {"amount": 50000000, "currency": "INR"},
      "min_net_worth": 20000000
    },
    "technical": {
      "min_years_experience": 2,
      "required_equipment": ["Cloud Infrastructure Platform", "Cybersecurity Monitoring System"],
      "min_team_size": 5
    },
    "legal": {
      "entity_type": "Public Limited Company",
      "no_outstanding_lawsuits": False
    },
    "experience": {
      "projects_completed": 3,
      "relevant_projects": ["Software Development", "Data Analytics Implementation"]
    },
    "certifications": ["CMMI Level 5", "ISO 27001"],
    "geographic": {
      "allowed_countries": ["India"],
      "project_location": "Asia-Pacific Region"
    }
  }
}

TENDER_2 ={
  "eligibilityCriteria": {
    "financial": {
      "min_turnover": {"amount": 1500000, "currency": "USD"},
      "min_net_worth": 300000
    },
    "technical": {
      "min_years_experience": 10,
      "required_equipment": [
        "Heavy Duty Excavators",
        "Concrete Batching Plant",
        "Hydraulic Road Rollers"
      ],
      "min_team_size": 50
    },
    "legal": {
      "entity_type": "Sole Proprietorship",
      "no_outstanding_lawsuits": True
    },
    "experience": {
      "projects_completed": 20,
      "relevant_projects": [
        "Highway Construction",
        "Bridge Rehabilitation",
        "Urban Drainage Systems"
      ]
    },
    "certifications": [
      "ISO 9001 Quality Management",
      "ISO 14001 Environmental Management"
    ],
    "geographic": {
      "allowed_countries": ["Brazil", "Argentina"],
      "project_location": "South America Region"
    }
  }
}
# ──────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = compare_eligibility(TENDER_1, TENDER_2)

    print("=" * 60)
    print(f"  OVERALL SIMILARITY SCORE:  {result['overall_similarity']} / 100")
    print("=" * 60)

    print("\n--- Category Scores ---")
    for cat, score in result["category_scores"].items():
        weight = result["weights_used"].get(cat, 0)
        print(f"  {cat:<20s}  {score:>6.2f}  (weight: {weight:.3f})")

    print("\n--- Field-Level Details ---")
    for cat, fields in result["field_details"].items():
        print(f"\n  [{cat}]")
        for field, score in fields.items():
            print(f"    {field:<30s}  {score:>6.2f}")

    print()
