"""
detector.py
-----------
Core detection engine. Uses regular expressions to find sensitive/
confidential data patterns in document text, then applies a weighted
scoring system to classify the overall document risk level.

Why regex instead of an ML/NER model for this?
    Most of the target entities (Aadhaar, PAN, credit cards, IFSC codes,
    API keys) have a *fixed, well-defined structure*. Regex gives fast,
    deterministic, explainable detection with zero inference cost or
    external API dependency -- which is exactly what a compliance tool
    needs (false negatives from a probabilistic model are risky here).
    Free-text categories like "Confidential Business Information" are
    handled with a curated keyword list instead, since they don't have
    a fixed pattern.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List

from utils import get_logger, mask_value

logger = get_logger(__name__)


@dataclass
class Finding:
    category: str
    value: str          # raw matched value
    masked_value: str    # redacted value, safe to display
    severity: str        # "High" / "Medium" / "Low"


# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
# Each pattern is intentionally anchored/bounded to reduce false positives.
# Severity weight reflects how damaging exposure of that data type is.
PATTERNS: Dict[str, dict] = {
    "Aadhaar Number": {
        # 12 digits, optionally grouped as 4-4-4 (with space or hyphen)
        "pattern": r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b",
        "severity": "High",
        "weight": 10,
    },
    "PAN Number": {
        # Indian PAN: 5 letters, 4 digits, 1 letter (e.g. ABCDE1234F)
        "pattern": r"\b[A-Z]{5}[0-9]{4}[A-Z]\b",
        "severity": "High",
        "weight": 10,
    },
    "Email Address": {
        "pattern": r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b",
        "severity": "Medium",
        "weight": 3,
    },
    "Phone Number": {
        # Indian mobile numbers, with or without +91, and generic 10-digit numbers
        "pattern": r"\b(?:\+91[\s-]?)?[6-9]\d{9}\b",
        "severity": "Medium",
        "weight": 4,
    },
    "Credit Card Number": {
        # 16 digits, grouped in 4s, with optional spaces/hyphens
        "pattern": r"\b(?:\d{4}[\s-]){3}\d{4}\b",
        "severity": "High",
        "weight": 10,
    },
    "Bank Account Number": {
        # Heuristic: 9-18 consecutive digits, not already matched as card/Aadhaar/phone.
        # We keep this conservative and rely on post-filtering to avoid double counting.
        "pattern": r"\b\d{9,18}\b",
        "severity": "High",
        "weight": 8,
    },
    "IFSC Code": {
        # 4 letters + 0 + 6 alphanumeric (standard Indian IFSC format)
        "pattern": r"\b[A-Z]{4}0[A-Z0-9]{6}\b",
        "severity": "Medium",
        "weight": 5,
    },
    "API Key": {
        # Common API key shapes: sk-..., AIza..., long alphanumeric tokens after "key="/"api_key:"
        "pattern": r"(?:sk-[A-Za-z0-9]{20,}|AIza[A-Za-z0-9_\-]{20,}|(?:api[_-]?key|token)\s*[:=]\s*['\"]?[A-Za-z0-9_\-]{16,}['\"]?)",
        "severity": "High",
        "weight": 10,
    },
    "Password": {
        # "password: xxxx" / "pwd=xxxx" style declarations in text/config-like content
        "pattern": r"(?:password|pwd|passwd)\s*[:=]\s*['\"]?\S{4,}['\"]?",
        "severity": "High",
        "weight": 10,
    },
    "Employee ID": {
        # Common corporate ID shapes: EMP1234, EMP-1234, ID00123
        "pattern": r"\b(?:EMP|EMPID|ID)[-]?\d{3,6}\b",
        "severity": "Low",
        "weight": 2,
    },
}

# Free-text business-confidentiality signals (no fixed structure -> keyword based)
CONFIDENTIAL_KEYWORDS = [
    "confidential", "internal use only", "do not distribute", "trade secret",
    "proprietary", "strictly private", "not for public release", "nda",
    "under embargo", "restricted access",
]

# IFSC / PAN / Aadhaar / card matches should not also be double-counted as a
# generic "Bank Account Number" - we filter overlaps after collecting matches.
_STRUCTURED_CATEGORIES = ["Aadhaar Number", "PAN Number", "Credit Card Number", "IFSC Code"]


def _detect_pattern_matches(text: str) -> List[Finding]:
    findings: List[Finding] = []
    already_matched_spans: List[tuple] = []

    # Run structured (high-confidence) patterns first so we can exclude
    # their character spans from the looser "Bank Account Number" pattern.
    ordered_categories = _STRUCTURED_CATEGORIES + [
        c for c in PATTERNS if c not in _STRUCTURED_CATEGORIES
    ]

    for category in ordered_categories:
        info = PATTERNS[category]
        for m in re.finditer(info["pattern"], text, flags=re.IGNORECASE):
            span = m.span()

            if category == "Bank Account Number" and any(
                span[0] < e and span[1] > s for (s, e) in already_matched_spans
            ):
                continue  # overlaps with an already-detected structured entity

            value = m.group().strip()
            findings.append(
                Finding(
                    category=category,
                    value=value,
                    masked_value=mask_value(value),
                    severity=info["severity"],
                )
            )
            already_matched_spans.append(span)

    return findings


def _detect_confidential_keywords(text: str) -> List[Finding]:
    findings = []
    lower_text = text.lower()
    for kw in CONFIDENTIAL_KEYWORDS:
        if kw in lower_text:
            findings.append(
                Finding(
                    category="Confidential Business Information",
                    value=kw,
                    masked_value=kw,  # keywords aren't sensitive themselves, no need to mask
                    severity="Medium",
                )
            )
    return findings


def detect_sensitive_data(text: str) -> List[Finding]:
    """Run all detectors and return a combined list of findings."""
    if not text:
        return []

    findings = _detect_pattern_matches(text)
    findings += _detect_confidential_keywords(text)

    logger.info(f"Detected {len(findings)} sensitive data findings.")
    return findings


# ---------------------------------------------------------------------------
# Risk scoring
# ---------------------------------------------------------------------------
@dataclass
class RiskAssessment:
    score: int
    level: str  # "Low Risk" / "Medium Risk" / "High Risk"
    breakdown: Dict[str, int] = field(default_factory=dict)
    explanation: str = ""


def classify_risk(findings: List[Finding]) -> RiskAssessment:
    """
    Compute a weighted risk score from findings and map it to a risk band.

    Scoring logic:
        - Each finding contributes its category's `weight` (defined in PATTERNS,
          or a fixed value for keyword-based categories).
        - High-severity categories (Aadhaar, PAN, card numbers, API keys,
          passwords, bank accounts) weigh far more heavily than low-severity
          ones (employee IDs), since their exposure carries greater
          regulatory/financial consequence.
        - Thresholds:
            score == 0            -> Low Risk
            1 <= score <= 15       -> Medium Risk
            score > 15             -> High Risk
        These thresholds mean even a single Aadhaar/PAN/card/API-key/password
        hit (weight 10) pushes a document out of "Low Risk", and two or more
        such high-severity items push it into "High Risk".
    """
    weight_lookup = {cat: info["weight"] for cat, info in PATTERNS.items()}
    weight_lookup["Confidential Business Information"] = 3

    breakdown: Dict[str, int] = {}
    total_score = 0

    for f in findings:
        w = weight_lookup.get(f.category, 1)
        breakdown[f.category] = breakdown.get(f.category, 0) + w
        total_score += w

    if total_score == 0:
        level = "Low Risk"
    elif total_score <= 15:
        level = "Medium Risk"
    else:
        level = "High Risk"

    explanation = (
        f"Total weighted risk score: {total_score}. "
        f"Score is the sum of severity weights across all detected items "
        f"(High severity items = 8-10 pts each, Medium = 3-5 pts, Low = 2 pts). "
        f"Bands: 0 = Low Risk, 1-15 = Medium Risk, 16+ = High Risk."
    )

    return RiskAssessment(score=total_score, level=level, breakdown=breakdown, explanation=explanation)
