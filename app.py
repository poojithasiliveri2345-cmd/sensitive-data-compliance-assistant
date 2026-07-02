"""
app.py
------
Main entry point: a Streamlit application that ties together parsing,
detection, risk classification, AI summarization, and Q&A into a single
professional UI.

Run with:
    streamlit run app.py
"""

import os
from collections import Counter

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from parser import parse_document, ParsingError
from detector import detect_sensitive_data, classify_risk
from summarizer import generate_compliance_summary
from qa import answer_question
from utils import get_logger, validate_uploaded_file, ValidationError

load_dotenv()  # pulls GEMINI_API_KEY from .env into os.environ
logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Sensitive Data Detection & Compliance Assistant",
    page_icon="🛡️",
    layout="wide",
)

RISK_COLORS = {
    "Low Risk": "#22c55e",
    "Medium Risk": "#f59e0b",
    "High Risk": "#ef4444",
}

st.markdown(
    """
    <style>
    .risk-badge {
        display: inline-block;
        padding: 10px 24px;
        border-radius: 8px;
        font-size: 20px;
        font-weight: 700;
        color: white;
        text-align: center;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialization
# ---------------------------------------------------------------------------
if "doc_text" not in st.session_state:
    st.session_state.doc_text = None
if "findings" not in st.session_state:
    st.session_state.findings = None
if "risk" not in st.session_state:
    st.session_state.risk = None
if "summary" not in st.session_state:
    st.session_state.summary = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "csv_df" not in st.session_state:
    st.session_state.csv_df = None
if "filename" not in st.session_state:
    st.session_state.filename = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🛡️ Compliance Assistant")
    st.caption("AI-powered sensitive data detection & compliance reporting")

    st.markdown("---")
    st.markdown("**Supported formats:** PDF, TXT, CSV")
    st.markdown("**Detects:** Aadhaar, PAN, Email, Phone, Card, Bank A/C, "
                "IFSC, API Keys, Passwords, Employee IDs, Confidential terms")

    st.markdown("---")
    if not os.getenv("GEMINI_API_KEY"):
        st.warning(
            "⚠️ GEMINI_API_KEY not set. AI summary/Q&A will use a rule-based "
            "fallback. Add your key to `.env` to enable full AI features.",
            icon="⚠️",
        )
    else:
        st.success("✅ Gemini API key detected.")

    if st.button("🔄 Reset / New Document", use_container_width=True):
        for key in ["doc_text", "findings", "risk", "summary", "chat_history", "csv_df", "filename"]:
            st.session_state[key] = None if key != "chat_history" else []
        st.rerun()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Sensitive Data Detection & Compliance Assistant")
st.write(
    "Upload a document to automatically detect sensitive information, "
    "assess compliance risk, and ask questions about its contents."
)

# ---------------------------------------------------------------------------
# 1. File upload
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader(
    "Upload a document (PDF, TXT, or CSV)", type=["pdf", "txt", "csv"]
)

if uploaded_file is not None and uploaded_file.name != st.session_state.filename:
    # New file uploaded -> reset previous state and (re)process
    try:
        validate_uploaded_file(uploaded_file)

        with st.spinner("📄 Parsing document..."):
            file_bytes = uploaded_file.read()
            text, df = parse_document(uploaded_file.name, file_bytes)

        with st.spinner("🔍 Scanning for sensitive data..."):
            findings = detect_sensitive_data(text)
            risk = classify_risk(findings)

        st.session_state.doc_text = text
        st.session_state.findings = findings
        st.session_state.risk = risk
        st.session_state.csv_df = df
        st.session_state.filename = uploaded_file.name
        st.session_state.summary = None
        st.session_state.chat_history = []

        st.success(f"✅ Processed '{uploaded_file.name}' successfully.")

    except ValidationError as e:
        st.error(f"❌ Validation error: {e}")
    except ParsingError as e:
        st.error(f"❌ Parsing error: {e}")
    except Exception as e:
        logger.exception("Unexpected error during document processing")
        st.error(f"❌ Unexpected error: {e}")

# ---------------------------------------------------------------------------
# Main results area (only shown once a document has been processed)
# ---------------------------------------------------------------------------
if st.session_state.doc_text is not None:
    findings = st.session_state.findings
    risk = st.session_state.risk

    st.markdown("---")

    # --- Risk indicator ---
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        color = RISK_COLORS[risk.level]
        st.markdown(
            f'<div class="risk-badge" style="background-color:{color};">{risk.level}</div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card"><h3>{risk.score}</h3>'
            f'<p>Risk Score</p></div>',
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card"><h3>{len(findings)}</h3>'
            f'<p>Sensitive Items Detected</p></div>',
            unsafe_allow_html=True,
        )

    with st.expander("ℹ️ How is the risk score calculated?"):
        st.write(risk.explanation)
        if risk.breakdown:
            st.write("**Score contribution by category:**")
            for cat, pts in sorted(risk.breakdown.items(), key=lambda x: -x[1]):
                st.write(f"- {cat}: {pts} pts")

    # --- Sensitive data table ---
    st.markdown("### 🔎 Detected Sensitive Data")
    if findings:
        table_data = [
            {
                "Category": f.category,
                "Value (masked)": f.masked_value,
                "Severity": f.severity,
            }
            for f in findings
        ]
        findings_df = pd.DataFrame(table_data)
        st.dataframe(findings_df, use_container_width=True, hide_index=True)

        with st.expander("📊 Category breakdown"):
            counts = Counter(f.category for f in findings)
            counts_df = pd.DataFrame(
                {"Category": list(counts.keys()), "Count": list(counts.values())}
            ).sort_values("Count", ascending=False)
            st.bar_chart(counts_df.set_index("Category"))
    else:
        st.info("No sensitive data patterns were detected in this document.")

    # --- Raw CSV preview (if applicable) ---
    if st.session_state.csv_df is not None:
        with st.expander("📋 View uploaded CSV data"):
            st.dataframe(st.session_state.csv_df, use_container_width=True)

    # --- AI Summary ---
    st.markdown("### 🧠 AI Compliance Summary")
    if st.button("Generate Compliance Summary", type="primary"):
        findings_by_category = Counter(f.category for f in findings)
        with st.spinner("🤖 Generating AI compliance summary..."):
            summary = generate_compliance_summary(
                findings_by_category=dict(findings_by_category),
                risk_level=risk.level,
                risk_score=risk.score,
                doc_text=st.session_state.doc_text,
            )
        st.session_state.summary = summary

    if st.session_state.summary:
        st.markdown(st.session_state.summary)

    # --- Q&A Chat interface ---
    st.markdown("### 💬 Ask Questions About This Document")
    st.caption(
        'Try: "What sensitive data exists?", "How many email addresses are present?", '
        '"Summarize this document.", "What compliance risks were identified?"'
    )

    for turn in st.session_state.chat_history:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    user_question = st.chat_input("Ask a question about the uploaded document...")
    if user_question:
        st.session_state.chat_history.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        findings_by_category = Counter(f.category for f in findings)
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = answer_question(
                    question=user_question,
                    doc_text=st.session_state.doc_text,
                    findings_by_category=dict(findings_by_category),
                    risk_level=risk.level,
                    chat_history=st.session_state.chat_history[:-1],  # exclude current Q
                )
            st.markdown(answer)
        st.session_state.chat_history.append({"role": "model", "content": answer})

else:
    st.info("👆 Upload a PDF, TXT, or CSV file to get started.")
