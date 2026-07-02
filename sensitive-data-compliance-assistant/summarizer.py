"""
summarizer.py
-------------
Generates an AI-powered compliance/security summary using the Gemini API.

The prompt is grounded in the *actual detection results* from detector.py
(counts per category + risk level) rather than asking the model to re-detect
sensitive data itself. This is important: regex is deterministic and
auditable, while an LLM re-scanning raw text for PII is more likely to
hallucinate or miss items. The LLM's job here is reasoning/writing
(compliance framing, remediation advice), not re-detection.
"""

import os
from typing import Dict, List

import google.generativeai as genai

from utils import get_logger

logger = get_logger(__name__)

MODEL_NAME = "gemini-1.5-flash"  # fast + cheap, good enough for summarization


class SummarizerError(Exception):
    pass


def _configure_gemini() -> None:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise SummarizerError(
            "GEMINI_API_KEY not found. Add it to your .env file (see .env.example)."
        )
    genai.configure(api_key=api_key)


def _build_prompt(findings_by_category: Dict[str, int], risk_level: str, risk_score: int, doc_preview: str) -> str:
    findings_lines = "\n".join(
        f"- {category}: {count} instance(s)" for category, count in findings_by_category.items()
    ) or "- No sensitive data detected."

    prompt = f"""You are a data privacy and compliance analyst. Based on the automated
scan results below (produced by a deterministic regex-based detector, already
computed and NOT to be re-derived by you), write a concise professional
compliance report.

SCAN RESULTS:
{findings_lines}

Risk Score: {risk_score}
Risk Level: {risk_level}

DOCUMENT PREVIEW (first ~1500 characters, for context only, do not quote it verbatim):
\"\"\"{doc_preview[:1500]}\"\"\"

Write the report in exactly these three sections, using markdown headers:

### Compliance Observations
(2-4 bullet points on what regulations/policies this data implicates,
e.g. data protection laws, PCI-DSS for card data, etc. Be specific to the
data types actually found.)

### Security Risks
(2-4 bullet points on concrete risks if this document were leaked/mishandled.)

### Suggested Remediation Steps
(3-5 actionable bullet points: e.g. redaction, encryption, access control,
retention policy, staff training -- tailored to what was actually found.)

Keep the tone professional and concise. Do not invent data types that were not
in the scan results."""
    return prompt


def generate_compliance_summary(
    findings_by_category: Dict[str, int],
    risk_level: str,
    risk_score: int,
    doc_text: str,
) -> str:
    """
    Call Gemini to produce the compliance summary. Falls back to a
    template-based summary if the API call fails, so the app remains usable
    without a live API key (useful for demos/offline grading).
    """
    try:
        _configure_gemini()
        model = genai.GenerativeModel(MODEL_NAME)
        prompt = _build_prompt(findings_by_category, risk_level, risk_score, doc_text)
        logger.info("Requesting compliance summary from Gemini...")
        response = model.generate_content(prompt)
        return response.text
    except Exception as e:
        logger.error(f"Gemini summary generation failed: {e}")
        return _fallback_summary(findings_by_category, risk_level, risk_score)


def _fallback_summary(findings_by_category: Dict[str, int], risk_level: str, risk_score: int) -> str:
    """A rule-based summary used when the Gemini API is unavailable."""
    lines = ["### Compliance Observations"]
    if not findings_by_category:
        lines.append("- No sensitive data patterns were detected in this document.")
    else:
        for cat in findings_by_category:
            lines.append(f"- Detected {cat}, which may fall under data protection/privacy regulations.")

    lines += [
        "",
        "### Security Risks",
        f"- Overall risk score is {risk_score}, classified as **{risk_level}**.",
        "- Unauthorized access to this document could expose personal or financial data.",
        "",
        "### Suggested Remediation Steps",
        "- Restrict document access to authorized personnel only.",
        "- Apply redaction/masking to sensitive fields before sharing.",
        "- Store the document encrypted at rest and in transit.",
        "- Review data retention policy for this document type.",
        "",
        "*(Note: This is a fallback rule-based summary. Configure GEMINI_API_KEY for AI-generated analysis.)*",
    ]
    return "\n".join(lines)
