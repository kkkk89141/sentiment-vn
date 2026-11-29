"""Text normalization and TF-IDF preprocessing for the baseline models."""

import unicodedata

from sklearn.feature_extraction.text import TfidfVectorizer


def normalize_text(text: str) -> str:
    """Normalize Unicode and whitespace without removing sentiment cues."""
    normalized = unicodedata.normalize("NFC", text).lower()
    return " ".join(normalized.split())


def build_tfidf_vectorizer() -> TfidfVectorizer:
    """Build the W07 word unigram/bigram vectorizer."""
    return TfidfVectorizer(
        preprocessor=normalize_text,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )