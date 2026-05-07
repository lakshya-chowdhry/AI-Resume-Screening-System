from __future__ import annotations

import re
from typing import List

import nltk


_STOPWORDS = None


def _ensure_nltk_resources() -> None:
    """
    Download required NLTK resources unconditionally on first call.
    Streamlit Cloud can have corrupted/partial NLTK zips, so we always
    force-download instead of relying on nltk.data.find().
    """
    global _STOPWORDS

    if _STOPWORDS is not None:
        return  # already initialised

    # Force download — safe to call even if already present
    nltk.download("punkt", quiet=True, force=True)
    nltk.download("punkt_tab", quiet=True, force=True)
    nltk.download("stopwords", quiet=True, force=True)

    from nltk.corpus import stopwords
    _STOPWORDS = set(stopwords.words("english"))


def clean_text(text: str) -> str:
    """
    Basic text normalisation: lowercase, remove non-alphabetic characters
    (keeping spaces), and collapse extra whitespace.
    """
    if not text:
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def preprocess_text(text: str) -> str:
    """
    Full preprocessing pipeline used for both resumes and job descriptions.
    """
    _ensure_nltk_resources()
    cleaned = clean_text(text)
    if not cleaned:
        return ""

    from nltk.tokenize import word_tokenize
    tokens = word_tokenize(cleaned)
    tokens = [t for t in tokens if t not in _STOPWORDS]
    return " ".join(tokens)


def tokenize(text: str) -> List[str]:
    """
    Convenience function that returns tokens after preprocessing.
    """
    processed = preprocess_text(text)
    return processed.split() if processed else []