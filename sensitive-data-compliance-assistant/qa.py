"""
qa.py
-----
Handles question-answering over the uploaded document.

Design note on RAG:
    Classic RAG (vector DB + embedding retrieval) is built to solve the
    problem of a corpus too large to fit in an LLM's context window. Here
    we're dealing with ONE document at a time, and Gemini 1.5 Flash has a
    1M-token context window -- large enough to fit the vast majority of
    single PDFs/TXT/CSV files whole. So for the common case, we simply
    "stuff" the full document (plus the detection results, so the model
    doesn't have to re-derive them) into the prompt. This is simpler,
    more accurate (no retrieval misses), and avoids an unnecessary
    embedding-API dependency.

    For unusually large documents (beyond a configurable character
    threshold) we fall back to a lightweight retrieval step: split the
    text into overlapping chunks (utils.chunk_text) and rank chunks by
    TF-IDF cosine similarity to the question, then feed only the
    top-k chunks to the model. This keeps the app scalable to
    multi-document / large-document use without requiring a vector DB
    (FAISS/Chroma are listed as optional bonus tech -- this achieves the
    same retrieval goal with a lighter dependency footprint, suitable for
    an internship-scale project).
"""

import os
from typing import Dict, List

import google.generativeai as genai
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from utils import get_logger, chunk_text
from summarizer import MODEL_NAME, SummarizerError, _configure_gemini

logger = get_logger(__name__)

# Above this character count we switch from "stuff everything" to
# "retrieve top-k relevant chunks" mode.
LARGE_DOC_THRESHOLD = 40_000
TOP_K_CHUNKS = 5


def _retrieve_relevant_chunks(question: str, text: str) -> str:
    """Lightweight TF-IDF based retrieval for large documents."""
    chunks = chunk_text(text, chunk_size=800, overlap=100)
    if not chunks:
        return text

    vectorizer = TfidfVectorizer(stop_words="english")
    try:
        chunk_vectors = vectorizer.fit_transform(chunks + [question])
    except ValueError:
        # e.g. text was all stopwords -- fall back to first N chunks
        return "\n".join(chunks[:TOP_K_CHUNKS])

    question_vector = chunk_vectors[-1]
    chunk_matrix = chunk_vectors[:-1]
    similarities = cosine_similarity(question_vector, chunk_matrix).flatten()

    top_indices = similarities.argsort()[::-1][:TOP_K_CHUNKS]
    top_indices = sorted(top_indices)  # preserve original document order
    selected = [chunks[i] for i in top_indices]

    logger.info(f"RAG retrieval selected {len(selected)} of {len(chunks)} chunks.")
    return "\n---\n".join(selected)


def answer_question(
    question: str,
    doc_text: str,
    findings_by_category: Dict[str, int],
    risk_level: str,
    chat_history: List[dict] = None,
) -> str:
    """
    Answer a user's question about the uploaded document.

    Args:
        question: user's natural-language question
        doc_text: full extracted document text
        findings_by_category: counts of each sensitive-data category found
        risk_level: overall risk classification
        chat_history: optional list of {"role": "user"/"model", "content": str}
                       for multi-turn conversational context

    Returns:
        Model-generated answer string.
    """
    if not question or not question.strip():
        return "Please enter a question."

    try:
        _configure_gemini()
    except SummarizerError as e:
        return f"⚠️ {e}"

    # Decide context strategy based on document size
    if len(doc_text) > LARGE_DOC_THRESHOLD:
        context = _retrieve_relevant_chunks(question, doc_text)
        context_note = "(Note: showing retrieved relevant excerpts, document is large)"
    else:
        context = doc_text
        context_note = "(Full document provided as context)"

    findings_summary = "\n".join(
        f"- {cat}: {count}" for cat, count in findings_by_category.items()
    ) or "- No sensitive data detected."

    system_context = f"""You are a compliance assistant answering questions about a specific
uploaded document. Use ONLY the information below to answer. If the answer
isn't in the provided content, say so honestly rather than guessing.

DETECTED SENSITIVE DATA SUMMARY:
{findings_summary}

OVERALL RISK LEVEL: {risk_level}

DOCUMENT CONTENT {context_note}:
\"\"\"{context}\"\"\"

Answer the user's question below concisely and accurately."""

    try:
        model = genai.GenerativeModel(MODEL_NAME)

        # Build multi-turn history if provided, so follow-up questions
        # ("what about the second one?") retain conversational context.
        history_for_model = []
        if chat_history:
            for turn in chat_history:
                role = "user" if turn["role"] == "user" else "model"
                history_for_model.append({"role": role, "parts": [turn["content"]]})

        chat = model.start_chat(history=history_for_model)
        full_prompt = f"{system_context}\n\nQUESTION: {question}"
        response = chat.send_message(full_prompt)
        return response.text
    except Exception as e:
        logger.error(f"QA generation failed: {e}")
        return f"⚠️ Could not generate an answer right now: {e}"
