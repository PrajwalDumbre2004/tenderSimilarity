"""
Commercial Terms Comparator
============================
Compares commercial terms between two tenders using deterministic,
field-level comparison with type-aware scoring.

Techniques used:
  - Numeric fields:   ratio similarity   →  min(a,b) / max(a,b) × 100
  - Boolean fields:   exact match        →  100 or 0
  - String fields:    exact / fuzzy match (case-insensitive)
  - List[str] fields: Jaccard similarity with fuzzy element matching
  - List[object]:     best-match pairing by key field, then avg sub-field scores
  - Nested objects:   decompose → compare sub-fields → average
"""

from __future__ import annotations
import json
from difflib import SequenceMatcher
from typing import Any


# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

# Weights per top-level section (must sum to 1.0)
SECTION_WEIGHTS: dict[str, float] = {
    "emd":                      0.15,
    "performance_security":     0.15,
    "payment_terms":            0.25,
    "penalties":                0.20,
    "price_variation_clause":   0.10,
    "taxes":                    0.05,
    "bid_validity_days":        0.10,
}

# Threshold above which two list items are considered a fuzzy match (0-1)
FUZZY_MATCH_THRESHOLD: float = 0.80

# Approximate exchange rates TO INR (1 unit of currency = X INR)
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


def fuzzy_string_score(a: str | None, b: str | None) -> float:
    """Return fuzzy similarity in [0, 100]."""
    return fuzzy_string_similarity(a, b) * 100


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
# Helper: INR normalisation
# ──────────────────────────────────────────────────────────────────────

def _to_inr(amount: float | int | None, currency: str | None) -> float | None:
    """Convert an amount to INR.  Returns None if the currency is unknown."""
    if amount is None or currency is None:
        return None
    rate = CURRENCY_TO_INR.get(currency.strip().upper())
    if rate is None:
        return None
    return amount * rate


def _ensure_list(val: Any) -> list:
    """Coerce a value to a list (handles str, None, or already-list)."""
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, list):
        return val
    return [str(val)]


# ──────────────────────────────────────────────────────────────────────
# Milestone list-of-objects comparator
# ──────────────────────────────────────────────────────────────────────

def compare_milestones(list_a: list[dict], list_b: list[dict]) -> float:
    """
    Compare two lists of milestone objects.
    Each milestone has {"stage": str, "percentage": float}.

    Uses best-match pairing by fuzzy stage-name similarity:
      1. For each milestone in A, find best match in B (by stage name).
      2. If match ratio >= threshold, compare percentage values.
      3. Unmatched milestones score 0.
      4. Final = sum(pair scores) / max(len_A, len_B).

    Returns score in [0, 100].
    """
    if not list_a and not list_b:
        return 100.0
    if not list_a or not list_b:
        return 0.0

    matched_b: set[int] = set()
    pair_scores: list[float] = []

    for ms_a in list_a:
        stage_a = ms_a.get("stage", "")
        best_stage_sim = 0.0
        best_idx = -1

        for idx_b, ms_b in enumerate(list_b):
            if idx_b in matched_b:
                continue
            stage_b = ms_b.get("stage", "")
            sim = fuzzy_string_similarity(stage_a, stage_b)
            if sim > best_stage_sim:
                best_stage_sim = sim
                best_idx = idx_b

        if best_stage_sim >= FUZZY_MATCH_THRESHOLD and best_idx != -1:
            matched_b.add(best_idx)
            # Weighted: 40% stage-name similarity + 60% percentage similarity
            pct_sim = numeric_similarity(
                ms_a.get("percentage", 0),
                list_b[best_idx].get("percentage", 0),
            )
            pair_score = (best_stage_sim * 100) * 0.4 + pct_sim * 0.6
            pair_scores.append(pair_score)
        else:
            pair_scores.append(0.0)

    # Account for extra milestones in B that were never matched
    unmatched_b_count = len(list_b) - len(matched_b)
    pair_scores.extend([0.0] * unmatched_b_count)

    denominator = max(len(list_a), len(list_b))
    return sum(pair_scores) / denominator if denominator else 100.0


# ──────────────────────────────────────────────────────────────────────
# Section-level comparators
# ──────────────────────────────────────────────────────────────────────

def compare_emd(a: dict, b: dict) -> tuple[float, dict]:
    """Compare EMD (Earnest Money Deposit) terms.

    Supports both nested schema  {"amount": {"value": N, "currency": "INR"}}
    and flat schema              {"amount": N, "currency": "INR"}.
    """
    scores: dict[str, float] = {}

    # required (bool)
    scores["required"] = boolean_similarity(
        a.get("required"), b.get("required")
    )

    # --- amount + currency: handle nested or flat ---
    raw_a = a.get("amount")
    raw_b = b.get("amount")

    if isinstance(raw_a, dict):
        val_a = raw_a.get("value")
        curr_a = raw_a.get("currency")
        pct_a = raw_a.get("percentage_of_estimated_cost")
    else:
        val_a = raw_a
        curr_a = a.get("currency")
        pct_a = a.get("percentage_of_estimated_cost")

    if isinstance(raw_b, dict):
        val_b = raw_b.get("value")
        curr_b = raw_b.get("currency")
        pct_b = raw_b.get("percentage_of_estimated_cost")
    else:
        val_b = raw_b
        curr_b = b.get("currency")
        pct_b = b.get("percentage_of_estimated_cost")

    val_a_inr = _to_inr(val_a, curr_a)
    val_b_inr = _to_inr(val_b, curr_b)

    if val_a_inr is not None and val_b_inr is not None:
        scores["amount.value (INR)"] = numeric_similarity(val_a_inr, val_b_inr)
    else:
        # Fall back to raw numeric comparison when currencies are unknown
        scores["amount.value (INR)"] = numeric_similarity(val_a, val_b)

    # percentage_of_estimated_cost
    scores["amount.percentage_of_estimated_cost"] = numeric_similarity(pct_a, pct_b)

    # form (may be str or list)
    scores["form"] = jaccard_similarity_fuzzy(
        _ensure_list(a.get("form")), _ensure_list(b.get("form"))
    )

    # refund_timeline_days
    scores["refund_timeline_days"] = numeric_similarity(
        a.get("refund_timeline_days"), b.get("refund_timeline_days")
    )

    # forfeiture_conditions (list[str])
    scores["forfeiture_conditions"] = jaccard_similarity_fuzzy(
        _ensure_list(a.get("forfeiture_conditions")),
        _ensure_list(b.get("forfeiture_conditions")),
    )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_performance_security(a: dict, b: dict) -> tuple[float, dict]:
    """Compare performance security terms."""
    scores: dict[str, float] = {}

    scores["required"] = boolean_similarity(
        a.get("required"), b.get("required")
    )

    # Support both 'percentage_of_contract_value' and 'percentage'
    pct_a = a.get("percentage_of_contract_value") or a.get("percentage")
    pct_b = b.get("percentage_of_contract_value") or b.get("percentage")
    scores["percentage_of_contract_value"] = numeric_similarity(pct_a, pct_b)

    scores["form"] = jaccard_similarity_fuzzy(
        _ensure_list(a.get("form")), _ensure_list(b.get("form"))
    )

    scores["validity_days_after_completion"] = numeric_similarity(
        a.get("validity_days_after_completion"),
        b.get("validity_days_after_completion"),
    )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_payment_terms(a: dict, b: dict) -> tuple[float, dict]:
    """Compare payment terms. Handles both nested and flat schemas."""
    scores: dict[str, float] = {}

    # payment_type (string) — may not exist in flat schema
    scores["payment_type"] = string_similarity(
        a.get("payment_type"), b.get("payment_type")
    )

    # advance_payment — nested or flat
    adv_a = a.get("advance_payment")
    adv_b = b.get("advance_payment")

    if isinstance(adv_a, dict):
        adv_allowed_a = adv_a.get("allowed")
        adv_pct_a = adv_a.get("percentage")
        adv_against_a = adv_a.get("against")
    else:
        adv_allowed_a = None
        adv_pct_a = a.get("advance_payment_percentage")
        adv_against_a = None

    if isinstance(adv_b, dict):
        adv_allowed_b = adv_b.get("allowed")
        adv_pct_b = adv_b.get("percentage")
        adv_against_b = adv_b.get("against")
    else:
        adv_allowed_b = None
        adv_pct_b = b.get("advance_payment_percentage")
        adv_against_b = None

    scores["advance_payment.allowed"] = boolean_similarity(adv_allowed_a, adv_allowed_b)
    scores["advance_payment.percentage"] = numeric_similarity(adv_pct_a, adv_pct_b)
    scores["advance_payment.against"] = fuzzy_string_score(adv_against_a, adv_against_b)

    # milestone_based (flat) vs milestones (nested list)
    milestones_a = a.get("milestones")
    milestones_b = b.get("milestones")
    if isinstance(milestones_a, list) and isinstance(milestones_b, list):
        scores["milestones"] = compare_milestones(milestones_a, milestones_b)
    else:
        # flat schema: compare milestone_based as boolean
        scores["milestone_based"] = boolean_similarity(
            a.get("milestone_based"), b.get("milestone_based")
        )

    # retention_money — nested or flat
    ret_a = a.get("retention_money")
    ret_b = b.get("retention_money")

    if isinstance(ret_a, dict) and isinstance(ret_b, dict):
        scores["retention_money.applicable"] = boolean_similarity(
            ret_a.get("applicable"), ret_b.get("applicable")
        )
        scores["retention_money.percentage"] = numeric_similarity(
            ret_a.get("percentage"), ret_b.get("percentage")
        )
        scores["retention_money.release_conditions"] = jaccard_similarity_fuzzy(
            _ensure_list(ret_a.get("release_conditions")),
            _ensure_list(ret_b.get("release_conditions")),
        )
    else:
        # flat schema: retention_percentage
        scores["retention_percentage"] = numeric_similarity(
            a.get("retention_percentage"), b.get("retention_percentage")
        )

    # payment_release_days / payment_timeline_days
    pay_days_a = a.get("payment_release_days") or a.get("payment_timeline_days")
    pay_days_b = b.get("payment_release_days") or b.get("payment_timeline_days")
    scores["payment_release_days"] = numeric_similarity(pay_days_a, pay_days_b)

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_penalties(a: dict, b: dict) -> tuple[float, dict]:
    """Compare penalty terms. Handles both nested and flat schemas."""
    scores: dict[str, float] = {}

    # delay_penalty — nested or flat
    dp_a = a.get("delay_penalty")
    dp_b = b.get("delay_penalty")

    if isinstance(dp_a, dict) and isinstance(dp_b, dict):
        scores["delay_penalty.type"] = string_similarity(
            dp_a.get("type"), dp_b.get("type")
        )
        scores["delay_penalty.value"] = numeric_similarity(
            dp_a.get("value"), dp_b.get("value")
        )
        scores["delay_penalty.max_cap_percentage"] = numeric_similarity(
            dp_a.get("max_cap_percentage"), dp_b.get("max_cap_percentage")
        )
    else:
        # flat schema
        scores["delay_penalty_per_day"] = numeric_similarity(
            a.get("delay_penalty_per_day"), b.get("delay_penalty_per_day")
        )

    # liquidated_damages — nested or flat
    ld_a = a.get("liquidated_damages")
    ld_b = b.get("liquidated_damages")

    if isinstance(ld_a, dict) and isinstance(ld_b, dict):
        scores["liquidated_damages.applicable"] = boolean_similarity(
            ld_a.get("applicable"), ld_b.get("applicable")
        )
        scores["liquidated_damages.percentage_of_contract_value"] = numeric_similarity(
            ld_a.get("percentage_of_contract_value"),
            ld_b.get("percentage_of_contract_value"),
        )
    else:
        # flat schema: liquidated_damages_percentage, max_ld_percentage
        scores["liquidated_damages_percentage"] = numeric_similarity(
            a.get("liquidated_damages_percentage"),
            b.get("liquidated_damages_percentage"),
        )
        scores["max_ld_percentage"] = numeric_similarity(
            a.get("max_ld_percentage"), b.get("max_ld_percentage")
        )

    # termination_clause (flat schema only)
    if "termination_clause" in a or "termination_clause" in b:
        scores["termination_clause"] = boolean_similarity(
            a.get("termination_clause"), b.get("termination_clause")
        )

    # performance_penalty — nested
    pp_a = a.get("performance_penalty")
    pp_b = b.get("performance_penalty")

    if isinstance(pp_a, dict) and isinstance(pp_b, dict):
        scores["performance_penalty.applicable"] = boolean_similarity(
            pp_a.get("applicable"), pp_b.get("applicable")
        )
        scores["performance_penalty.conditions"] = jaccard_similarity_fuzzy(
            _ensure_list(pp_a.get("conditions")),
            _ensure_list(pp_b.get("conditions")),
        )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_price_variation_clause(a: dict, b: dict) -> tuple[float, dict]:
    """Compare price variation clause. Handles both nested and flat schemas."""
    scores: dict[str, float] = {}

    scores["allowed"] = boolean_similarity(
        a.get("allowed"), b.get("allowed")
    )

    # formula_reference or escalation_clause (may be bool in flat schema)
    ref_a = a.get("formula_reference") or a.get("escalation_clause")
    ref_b = b.get("formula_reference") or b.get("escalation_clause")
    # Coerce booleans to strings for fuzzy comparison
    if isinstance(ref_a, bool):
        ref_a = "yes" if ref_a else "no"
    if isinstance(ref_b, bool):
        ref_b = "yes" if ref_b else "no"
    scores["formula_reference"] = fuzzy_string_score(
        str(ref_a) if ref_a is not None else None,
        str(ref_b) if ref_b is not None else None,
    )

    scores["applicable_after_months"] = numeric_similarity(
        a.get("applicable_after_months"), b.get("applicable_after_months")
    )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_taxes(a: dict, b: dict) -> tuple[float, dict]:
    """Compare tax terms."""
    scores: dict[str, float] = {}

    scores["inclusive"] = boolean_similarity(
        a.get("inclusive"), b.get("inclusive")
    )

    scores["gst_applicable"] = boolean_similarity(
        a.get("gst_applicable"), b.get("gst_applicable")
    )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


def compare_bid_validity_days(a: int | float | None, b: int | float | None) -> tuple[float, dict]:
    """Compare bid validity days (single numeric value)."""
    score = numeric_similarity(a, b)
    return score, {"bid_validity_days": score}


def compare_risk_clauses(a: dict, b: dict) -> tuple[float, dict]:
    """Compare risk clauses (flat schema section)."""
    scores: dict[str, float] = {}

    scores["forfeiture_of_emd"] = fuzzy_string_score(
        str(a.get("forfeiture_of_emd") or ""),
        str(b.get("forfeiture_of_emd") or ""),
    )
    scores["blacklisting_clause"] = fuzzy_string_score(
        str(a.get("blacklisting_clause") or ""),
        str(b.get("blacklisting_clause") or ""),
    )
    scores["indemnity_required"] = boolean_similarity(
        a.get("indemnity_required"), b.get("indemnity_required")
    )
    scores["limitation_of_liability"] = boolean_similarity(
        a.get("limitation_of_liability"), b.get("limitation_of_liability")
    )

    avg = sum(scores.values()) / len(scores) if scores else 0.0
    return avg, scores


# ──────────────────────────────────────────────────────────────────────
# Section comparator registry
# ──────────────────────────────────────────────────────────────────────

SECTION_COMPARATORS = {
    "emd":                    compare_emd,
    "performance_security":   compare_performance_security,
    "payment_terms":          compare_payment_terms,
    "penalties":              compare_penalties,
    "price_variation_clause": compare_price_variation_clause,
    "price_variation":        compare_price_variation_clause,   # alias (flat schema)
    "taxes":                  compare_taxes,
    "bid_validity_days":      compare_bid_validity_days,
    "risk_clauses":           compare_risk_clauses,
}

# Map of alternate section names → canonical name (for weight lookup)
_SECTION_ALIASES: dict[str, str] = {
    "price_variation": "price_variation_clause",
}


# ──────────────────────────────────────────────────────────────────────
# Main comparison engine
# ──────────────────────────────────────────────────────────────────────

def compare_commercial_terms(tender_1: dict, tender_2: dict) -> dict[str, Any]:
    """
    Compare two tender commercial-terms JSONs.

    Parameters
    ----------
    tender_1, tender_2 : dict
        Each must contain a "commercialTerms" key.

    Returns
    -------
    dict with:
        - overall_similarity : float (0-100)
        - section_scores     : {section: score}
        - field_details      : {section: {field: score}}
        - weights_used       : {section: weight}
    """
    ct1 = tender_1.get("commercialTerms", {})
    ct2 = tender_2.get("commercialTerms", {})

    section_scores: dict[str, float] = {}
    field_details: dict[str, dict] = {}
    active_weights: dict[str, float] = {}

    # Collect all section keys from both tenders (covers both schemas)
    all_section_keys = set(ct1.keys()) | set(ct2.keys())

    for section in all_section_keys:
        comparator = SECTION_COMPARATORS.get(section)
        if comparator is None:
            continue  # unknown section — skip

        data_1 = ct1.get(section)
        data_2 = ct2.get(section)

        # Both tenders lack this section → skip
        if data_1 is None and data_2 is None:
            continue

        # One tender lacks the section → 0 similarity
        if data_1 is None or data_2 is None:
            section_scores[section] = 0.0
            field_details[section] = {"_note": "section missing in one tender"}
            canonical = _SECTION_ALIASES.get(section, section)
            active_weights[section] = SECTION_WEIGHTS.get(canonical, 0.05)
            continue

        score, details = comparator(data_1, data_2)
        section_scores[section] = round(score, 2)
        field_details[section] = {k: round(v, 2) for k, v in details.items()}
        canonical = _SECTION_ALIASES.get(section, section)
        active_weights[section] = SECTION_WEIGHTS.get(canonical, 0.05)

    # Normalise weights to sum to 1.0 (handles missing sections)
    total_weight = sum(active_weights.values())
    if total_weight == 0:
        overall = 0.0
    else:
        overall = sum(
            (active_weights[sec] / total_weight) * section_scores[sec]
            for sec in section_scores
        )

    return {
        "overall_similarity": round(overall, 2),
        "section_scores": section_scores,
        "field_details": field_details,
        "weights_used": {
            k: round(v / total_weight, 3) if total_weight else 0
            for k, v in active_weights.items()
        },
    }


# ──────────────────────────────────────────────────────────────────────
# Sample tender inputs  (edit these to test different scenarios)
# ──────────────────────────────────────────────────────────────────────

TENDER_1 = {
  "commercialTerms": {
    "emd": {
      "required": True,
      "amount": {
        "value": 8000000,
        "currency": "INR",
        "percentage_of_estimated_cost": 5
      },
      "form": ["Insurance Bond"],
      "refund_timeline_days": 60,
      "forfeiture_conditions": [
        "Failure to furnish performance security",
        "Bid validity extension refusal"
      ]
    },
    "performance_security": {
      "required": True,
      "percentage_of_contract_value": 15,
      "form": ["Bank Guarantee"],
      "validity_days_after_completion": 180
    },
    "payment_terms": {
      "payment_type": "stage_completion",
      "advance_payment": {
        "allowed": True,
        "percentage": 5,
        "against": "Irrevocable Bank Guarantee"
      },
      "milestones": [
        { "stage": "Engineering", "percentage": 25 },
        { "stage": "Procurement", "percentage": 40 },
        { "stage": "Commissioning", "percentage": 25 }
      ],
      "retention_money": {
        "applicable": True,
        "percentage": 5,
        "release_conditions": [
          "50% after commissioning",
          "50% after 12 months performance guarantee"
        ]
      },
      "payment_release_days": 60
    },
    "penalties": {
      "delay_penalty": {
        "type": "percentage_per_week",
        "value": 0.25,
        "max_cap_percentage": 20
      },
      "liquidated_damages": {
        "applicable": True,
        "percentage_of_contract_value": 10
      },
      "performance_penalty": {
        "applicable": True,
        "conditions": [
          "Failure to achieve output capacity",
          "Environmental non-compliance"
        ]
      }
    },
    "price_variation_clause": {
      "allowed": True,
      "formula_reference": "WPI composite formula",
      "applicable_after_months": 12
    },
    "taxes": {
      "inclusive": True,
      "gst_applicable": True
    },
    "bid_validity_days": 120
  }
}

TENDER_2 = {
    "commercialTerms": {
        "emd": {
            "required": True,
            "amount": {
                "value": 3000000,
                "currency": "INR",
                "percentage_of_estimated_cost": 2
            },
            "form": ["Bank Guarantee", "Fixed Deposit Receipt"],
            "refund_timeline_days": 30,
            "forfeiture_conditions": [
                "Bid withdrawal during validity",
                "Non-compliance with bid conditions"
            ]
        },
        "performance_security": {
            "required": True,
            "percentage_of_contract_value": 10,
            "form": ["Bank Guarantee", "Insurance Bond"],
            "validity_days_after_completion": 90
        },
        "payment_terms": {
            "payment_type": "milestone_based",
            "advance_payment": {
                "allowed": False,
                "percentage": 0,
                "against": ""
            },
            "milestones": [
                {"stage": "Design Approval", "percentage": 15},
                {"stage": "Material Delivery", "percentage": 35},
                {"stage": "Installation Complete", "percentage": 30},
                {"stage": "Final Acceptance", "percentage": 20}
            ],
            "retention_money": {
                "applicable": True,
                "percentage": 10,
                "release_conditions": [
                    "After defect liability period",
                    "Completion of warranty period"
                ]
            },
            "payment_release_days": 45
        },
        "penalties": {
            "delay_penalty": {
                "type": "percentage_per_week",
                "value": 1.0,
                "max_cap_percentage": 10
            },
            "liquidated_damages": {
                "applicable": True,
                "percentage_of_contract_value": 5
            },
            "performance_penalty": {
                "applicable": True,
                "conditions": [
                    "Failure to meet SLA uptime",
                    "Non-compliance with quality standards"
                ]
            }
        },
        "price_variation_clause": {
            "allowed": False,
            "formula_reference": "",
            "applicable_after_months": 0
        },
        "taxes": {
            "inclusive": False,
            "gst_applicable": True
        },
        "bid_validity_days": 90
    }
}


# ──────────────────────────────────────────────────────────────────────
# Run
# ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    result = compare_commercial_terms(TENDER_1, TENDER_2)

    print("=" * 65)
    print(f"  OVERALL COMMERCIAL SIMILARITY SCORE:  {result['overall_similarity']} / 100")
    print("=" * 65)

    print("\n--- Section Scores ---")
    for sec, score in result["section_scores"].items():
        weight = result["weights_used"].get(sec, 0)
        print(f"  {sec:<28s}  {score:>6.2f}  (weight: {weight:.3f})")

    print("\n--- Field-Level Details ---")
    for sec, fields in result["field_details"].items():
        print(f"\n  [{sec}]")
        for field, score in fields.items():
            print(f"    {field:<45s}  {score:>6.2f}")

    print()
