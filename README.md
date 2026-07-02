# Sensitive Data Detection & Compliance Assistant

An AI-powered Streamlit application that scans PDF, TXT, and CSV documents for
sensitive/confidential information, classifies overall compliance risk, generates
an AI compliance report, and lets users ask questions about the document via chat.

Built as a practical assignment demonstrating regex-based entity detection,
weighted risk scoring, prompt-grounded LLM summarization, and lightweight
retrieval-augmented Q&A — without unnecessary infrastructure overhead.

---

## Table of Contents
1. [Features](#features)
2. [Setup Instructions](#setup-instructions)
3. [Architecture Overview](#architecture-overview)
4. [AI/ML Approach](#aiml-approach)
5. [Project Structure](#project-structure)
6. [Deployment (Streamlit Community Cloud)](#deployment-streamlit-community-cloud)
7. [Challenges Faced](#challenges-faced)
8. [Future Improvements](#future-improvements)
9. [Demo Script (2–5 min)](#demo-script-2-5-min)
10. [Interview Q&A](#interview-qa)
11. [Module & Function Reference](#module--function-reference)

---

## Features
- Upload PDF / TXT / CSV documents
- Detects: Aadhaar numbers, PAN numbers, emails, phone numbers, credit cards,
  bank account numbers, IFSC codes, API keys, passwords, employee IDs, and
  confidential-business-language keywords
- Weighted, explainable risk scoring → Low / Medium / High
- AI-generated compliance summary (Gemini API) with rule-based offline fallback
- Chat-based Q&A about the uploaded document
- Masked/redacted display of sensitive values in the UI (bonus: data masking)
- Audit logging to `logs/app.log`
- Clean, modular architecture with full exception handling

---

## Setup Instructions

### 1. Clone and enter the project
```bash
git clone <your-repo-url>
cd sensitive-data-compliance-assistant
```

### 2. Create a virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure your Gemini API key
```bash
cp .env.example .env
# Edit .env and paste your key from https://aistudio.google.com/app/apikey
```
> The app works even without a key — it falls back to a rule-based summary/QA
> so it can still be graded/demoed offline — but AI features are best with a
> real key.

### 5. Run the app
```bash
streamlit run app.py
```
Open the URL Streamlit prints (usually `http://localhost:8501`).

### 6. Try it
Upload `sample_documents/sample_confidential_doc.txt` to see detection,
risk scoring, AI summary, and Q&A in action.

---

## Architecture Overview

```
                ┌──────────────┐
   Upload  ───► │   app.py     │  (Streamlit UI / orchestration)
                └──────┬───────┘
                       │
       ┌───────────────┼────────────────┬─────────────────┐
       ▼               ▼                ▼                 ▼
  parser.py       detector.py     summarizer.py         qa.py
  (extract text)  (regex scan +   (Gemini prompt,       (context-stuffing /
                   risk scoring)   grounded in           lightweight RAG,
                                   detector output)       grounded in
                                                          detector output)
       │               │                │                 │
       └───────────────┴────────────────┴─────────────────┘
                              │
                        utils.py (logging,
                        validation, text helpers)
```

**Data flow:** file bytes → `parser.py` extracts plain text (+ DataFrame for
CSV) → `detector.py` regex-scans the text and produces a list of `Finding`
objects + a `RiskAssessment` → the UI renders the findings table and risk
badge → on demand, `summarizer.py` sends the *findings summary* (not raw PII)
plus a short document preview to Gemini to write the compliance report → the
chat interface routes each question to `qa.py`, which decides between
full-context stuffing or TF-IDF chunk retrieval depending on document size.

**Key architectural decision — separation of detection from generation:**
Regex detection is deterministic and auditable; the LLM is never asked to
"find" sensitive data itself, only to reason over already-detected counts.
This avoids hallucinated or missed PII in a compliance context, where
false negatives are costly.

---

## AI/ML Approach

| Task | Approach | Why |
|---|---|---|
| Entity detection | Rule-based regex + keyword matching | Aadhaar/PAN/card/IFSC/API-key formats are fixed-structure; regex is deterministic, explainable, and needs no inference cost. An LLM/NER model would add latency, cost, and non-determinism for something regex already solves reliably. |
| Risk classification | Weighted additive scoring | Transparent and defensible for a compliance tool — every point is traceable to a specific finding (see "How is the risk score calculated?" in the UI). |
| Compliance summary | Gemini 1.5 Flash, prompt grounded in detection results | LLM strength here is *reasoning/writing* (regulatory framing, remediation advice), not re-detecting PII. Grounding the prompt in already-computed counts prevents hallucination. |
| Document Q&A | Context-stuffing (default) + lightweight TF-IDF retrieval (large docs) | See below. |

### Why (and when) RAG is used
Classic RAG with a vector database (FAISS/Chroma) exists to solve *context
window limitations* across large or multi-document corpora. Here, the app
handles **one document at a time**, and Gemini 1.5 Flash's 1M-token context
window comfortably fits nearly every realistic PDF/TXT/CSV. So by default,
`qa.py` simply includes the full document text in the prompt — this is
simpler, avoids retrieval misses, and gives the model complete context.

For unusually large documents (> ~40,000 characters), the app switches to a
lightweight retrieval step: the text is chunked (`utils.chunk_text`, with
overlap to preserve boundary context), each chunk is TF-IDF vectorized
alongside the question, and the top-5 chunks by cosine similarity are fed to
the model. This achieves the same goal as vector-DB RAG (only send relevant
context) without adding a FAISS/Chroma dependency or an embedding-API cost —
an appropriate trade-off for this project's scale. The architecture is
modular enough that swapping in FAISS + embeddings later would only require
changes inside `qa.py`.

---

## Project Structure
```
sensitive-data-compliance-assistant/
├── app.py                          # Streamlit UI & orchestration
├── parser.py                       # PDF/TXT/CSV → plain text extraction
├── detector.py                     # Regex detection + risk scoring
├── summarizer.py                   # Gemini compliance summary generation
├── qa.py                           # Document Q&A (context-stuffing / RAG)
├── utils.py                        # Logging, validation, text helpers
├── requirements.txt
├── .env.example
├── README.md
├── sample_documents/
│   └── sample_confidential_doc.txt
└── assets/                         # screenshots / demo images
```

---

## Deployment (Streamlit Community Cloud)

1. Push this project to a public (or private) GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **"New app"**, select your repo, branch (`main`), and set the main
   file path to `app.py`.
4. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_key_here"
   ```
5. Click **Deploy**. Streamlit Cloud installs `requirements.txt`
   automatically and gives you a public URL (`https://<app-name>.streamlit.app`).
6. Add that URL to your submission as the "Working prototype deployment link."

---

## Challenges Faced
- **Balancing regex precision vs. recall:** a generic 9–18 digit pattern for
  bank account numbers easily collides with Aadhaar/card/phone numbers.
  Solved by matching structured (high-confidence) patterns first and
  excluding their character spans before applying the looser bank-account
  pattern.
- **Scanned/image-only PDFs:** `pdfplumber` returns empty text for image-only
  PDFs since there's no text layer. Handled with a clear error message
  rather than a silent empty result (OCR is noted as a future/bonus feature).
- **Keeping the LLM grounded:** early prompt versions let Gemini re-scan the
  document itself for PII, which occasionally produced counts that
  disagreed with the regex detector. Fixed by explicitly grounding the
  prompt in the detector's own output and instructing the model not to
  re-derive it.
- **Making the app usable without an API key:** since grading/demo
  environments may not always have Gemini configured, both `summarizer.py`
  and the app avoid hard failures — a rule-based fallback summary keeps the
  app fully functional offline.

---

## Future Improvements
- OCR support (e.g. `pytesseract`) for scanned/image-only PDFs
- True vector-based RAG (FAISS/Chroma + embeddings) for multi-document search
- One-click redacted-document export (auto-mask and download a sanitized copy)
- Multi-document batch upload and comparative risk dashboard
- Configurable/custom regex rule sets per organization
- Dockerfile for one-command local/deployment setup
- User authentication + persistent audit trail in a database

---

## Demo Script (2–5 min)

**[0:00–0:30] Intro**
"This is a Sensitive Data Detection & Compliance Assistant. It lets a user
upload a document, automatically detects sensitive information like Aadhaar
numbers, PAN, emails, card numbers, and API keys, scores the document's
compliance risk, and lets you chat with an AI about the findings."

**[0:30–1:15] Upload & detection**
Upload `sample_confidential_doc.txt`. Point out: "The app extracted the text,
ran it through a regex-based detector, and found these items" — scroll
through the sensitive data table, note values are masked for safe display.

**[1:15–2:00] Risk scoring**
Show the risk badge ("High Risk") and open "How is the risk score
calculated?" — "This isn't a black box — every point traces back to a
specific detected item, weighted by how sensitive it is."

**[2:00–3:00] AI summary**
Click "Generate Compliance Summary." "This calls Gemini, but I deliberately
don't let the model re-scan for PII itself — I pass it the counts my regex
detector already found, so it can't hallucinate data that isn't there. Its
job is to reason about compliance implications and remediation."

**[3:00–4:00] Q&A chat**
Ask: "How many email addresses are present?" and "What compliance risks were
identified?" — "For a single document, I skip a vector database and just
give the model the full text directly, since it easily fits the context
window. I explain in the README why I'd add real RAG only if this scaled to
multiple/huge documents."

**[4:00–4:30] Wrap-up**
"The architecture separates deterministic detection from AI reasoning
deliberately — that's the core design decision I'd want to walk through in
more detail."

---

## Interview Q&A

**Q: Why regex instead of an NER/ML model for PII detection?**
A: Most target entities (Aadhaar, PAN, cards, IFSC, API keys) have fixed,
well-documented formats. Regex gives deterministic, explainable, zero-latency
detection — important for a compliance tool where every flagged item needs
to be traceable to a rule. An ML model adds cost/latency and non-determinism
without a clear accuracy benefit for structured formats. I'd consider adding
an NER model specifically for free-text entities like names/addresses if that
were in scope.

**Q: Why didn't you use a vector database for the Q&A feature?**
A: RAG with FAISS/Chroma solves the problem of a corpus too large to fit in
a model's context window. For one document at a time, Gemini's context
window is large enough to include the whole thing directly — that's simpler
and avoids retrieval misses. I did implement a lightweight fallback (TF-IDF
chunk retrieval) for unusually large documents, and the architecture is
modular enough to swap in real embeddings-based RAG later.

**Q: How is the risk score calculated, and why that formula?**
A: Each detected item contributes a weight based on its category's severity
(e.g. Aadhaar/PAN/card/API-key/password = 10 pts, email = 3, employee ID =
2). The weights are summed; 0 = Low Risk, 1–15 = Medium, 16+ = High. It's
intentionally simple and additive so every point is auditable — a compliance
officer could recompute it by hand from the findings table.

**Q: How do you prevent false positives, e.g. a random 12-digit number being
flagged as Aadhaar?**
A: I can't fully eliminate format-collision false positives with pattern
matching alone (a real production system would combine regex with checksum
validation and/or contextual keywords). I do reduce overlap issues by
running the more specific/structured patterns (Aadhaar, PAN, card, IFSC)
first and excluding their matched spans before applying the looser
bank-account-number pattern.

**Q: What happens if the Gemini API is down or no key is configured?**
A: Both the summary and Q&A features catch API exceptions and fall back
to a rule-based response, so the app degrades gracefully instead of
crashing — this also makes it usable for offline grading.

**Q: How would you scale this to handle thousands of documents?**
A: I'd move to true vector-based RAG (embeddings + FAISS/Chroma) for
cross-document search, add a database for storing findings/audit logs
instead of in-memory session state, move detection to a background job
queue, and add batch upload support with async processing.

**Q: What's the biggest limitation of the current detection logic?**
A: It's pattern-based, so it can miss sensitive data with no fixed
structure (e.g. someone's name, a physical address, or context-dependent
"confidential" phrasing not in my keyword list) and can false-positive on
coincidental digit sequences. That's a reasonable trade-off for scope,
speed, and explainability, but I'd pair it with an NER model for
production-grade coverage.

---

## Module & Function Reference

### `utils.py`
- `get_logger()` — configures a shared logger writing to console and
  `logs/app.log` for audit purposes; guards against duplicate handlers since
  Streamlit reruns the script on every interaction.
- `validate_uploaded_file()` — checks extension, size, and non-emptiness
  before any parsing is attempted; raises `ValidationError` with a clear
  message on failure.
- `clean_text()` — normalizes whitespace/line endings so regex and chunking
  behave consistently regardless of source format.
- `chunk_text()` — splits text into overlapping chunks for the RAG fallback
  in `qa.py`.
- `mask_value()` — redacts a detected value to only its last N characters,
  used so the UI never displays raw sensitive data.

### `parser.py`
- `parse_pdf()` — extracts text per page via `pdfplumber`; raises a clear
  error for image-only/scanned PDFs with no text layer.
- `parse_txt()` — decodes with UTF-8, falling back to latin-1.
- `parse_csv()` — loads via pandas, returns both a flattened text version
  (for scanning) and the DataFrame (for UI table rendering).
- `parse_document()` — dispatches to the correct parser by file extension.

### `detector.py`
- `PATTERNS` — dict of regex + severity + weight per sensitive-data category.
- `_detect_pattern_matches()` — runs structured patterns first, tracks their
  spans, and excludes overlaps from the looser bank-account pattern.
- `_detect_confidential_keywords()` — flags business-confidentiality
  language that has no fixed structure.
- `detect_sensitive_data()` — combines both detectors into one findings list.
- `classify_risk()` — sums weighted scores into a `RiskAssessment` with a
  human-readable explanation and per-category breakdown.

### `summarizer.py`
- `_build_prompt()` — constructs a prompt grounded in already-computed
  findings/risk, instructing the model not to re-derive detection results.
- `generate_compliance_summary()` — calls Gemini; falls back to
  `_fallback_summary()` on any failure.

### `qa.py`
- `_retrieve_relevant_chunks()` — TF-IDF cosine-similarity retrieval used
  only for large documents.
- `answer_question()` — chooses full-context vs. retrieval based on
  document size, builds a grounded system prompt, and manages multi-turn
  chat history via Gemini's `start_chat()`.

### `app.py`
- Orchestrates the full pipeline: upload → validate → parse → detect →
  score → (on demand) summarize → chat Q&A, using `st.session_state` to
  persist results across Streamlit reruns.

---

## Note on Originality
This project was built from scratch for this assignment. No complete
project/repository was copied; standard library patterns (e.g. common
regex formats for PAN/Aadhaar, standard Streamlit session-state patterns)
were referenced from public documentation, as permitted by the assignment
instructions.
