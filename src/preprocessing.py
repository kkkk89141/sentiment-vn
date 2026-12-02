"""Text normalization, versioned teencode mapping, and TF-IDF builders for baselines."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

DEFAULT_TEENCODE_PATH = Path("configs/teencode.json")

# Matches normal alphanumeric tokens (including 1-char Vietnamese teencode like "k", "j")
# OR individual non-whitespace symbols/emojis so sentiment emojis are never dropped.
EMOJI_AWARE_TOKEN_PATTERN = r"(?u)\b\w+\b|[^\w\s]"

_ELONGATED_CHAR_RE = re.compile(r"([a-zà-ỹ])\1{2,}", flags=re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"\b[\wà-ỹÀ-Ỹ]+\b")


@lru_cache(maxsize=4)
def load_teencode_dict(path: str | Path = DEFAULT_TEENCODE_PATH) -> dict[str, str]:
    """Load the versioned teencode normalization dictionary."""
    file_path = Path(path)
    if not file_path.is_file():
        return {}
    raw: dict[str, str] = json.loads(file_path.read_text(encoding="utf-8"))
    return {
        unicodedata.normalize("NFC", k).strip().lower(): unicodedata.normalize("NFC", v).strip().lower()
        for k, v in raw.items()
        if k.strip() and v.strip()
    }


def _collapse_elongated_chars(text: str) -> str:
    """Reduce repeated trailing/inner letters (e.g., ``đẹpppp`` -> ``đẹp``, ``luônnnn`` -> ``luôn``)."""
    return _ELONGATED_CHAR_RE.sub(r"\1", text)


def _replace_teencode(text: str, mapping: dict[str, str]) -> str:
    if not mapping:
        return text
    return _WORD_TOKEN_RE.sub(lambda m: mapping.get(m.group(0), m.group(0)), text)


def normalize_text(
    text: str,
    *,
    use_teencode: bool = False,
    collapse_elongated: bool = False,
    teencode_map: dict[str, str] | None = None,
) -> str:
    """Normalize Unicode NFC and whitespace without removing negation or emoji cues.

    Default flags preserve exact W07 baseline v1 behavior.
    """
    normalized = unicodedata.normalize("NFC", str(text)).lower()
    if collapse_elongated:
        normalized = _collapse_elongated_chars(normalized)
    if use_teencode:
        mapping = teencode_map if teencode_map is not None else load_teencode_dict()
        normalized = _replace_teencode(normalized, mapping)
    return " ".join(normalized.split())


@dataclass(frozen=True)
class TextPreprocessor:
    """Picklable callable preprocessor for scikit-learn Pipelines (safe for ``joblib``)."""

    use_teencode: bool = False
    collapse_elongated: bool = False
    teencode_path: str = str(DEFAULT_TEENCODE_PATH)

    def __call__(self, text: str) -> str:
        mapping = load_teencode_dict(self.teencode_path) if self.use_teencode else None
        return normalize_text(
            text,
            use_teencode=self.use_teencode,
            collapse_elongated=self.collapse_elongated,
            teencode_map=mapping,
        )


def build_tfidf_vectorizer(
    *,
    mode: str = "word12",
    use_teencode: bool = False,
    collapse_elongated: bool = False,
    keep_emoji: bool = False,
    min_df: int = 1,
) -> TfidfVectorizer | FeatureUnion:
    """Build a TF-IDF feature extractor for W07 baseline v1 or E4 ablations.

    Modes:
    - ``word12``: W07 word unigram/bigram vectorizer (default, backward compatible)
    - ``word12_emoji``: word (1,2) with emoji + 1-char token retention
    - ``char35``: character ``char_wb`` n-gram (3,5) robust to typos/teencode
    - ``word_char``: ``FeatureUnion`` combining word (1,2) (emoji-aware) + char_wb (3,5)
    """
    preprocessor = (
        TextPreprocessor(
            use_teencode=use_teencode,
            collapse_elongated=collapse_elongated,
        )
        if (use_teencode or collapse_elongated)
        else normalize_text
    )

    if mode == "word12":
        kwargs: dict[str, object] = {
            "preprocessor": preprocessor,
            "ngram_range": (1, 2),
            "sublinear_tf": True,
            "min_df": min_df,
        }
        if keep_emoji:
            kwargs["token_pattern"] = EMOJI_AWARE_TOKEN_PATTERN
        return TfidfVectorizer(**kwargs)

    if mode == "word12_emoji":
        return TfidfVectorizer(
            preprocessor=preprocessor,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=min_df,
            token_pattern=EMOJI_AWARE_TOKEN_PATTERN,
        )

    if mode == "char35":
        return TfidfVectorizer(
            preprocessor=preprocessor,
            analyzer="char_wb",
            ngram_range=(3, 5),
            sublinear_tf=True,
            min_df=max(2, min_df),
        )

    if mode == "word_char":
        return FeatureUnion(
            [
                (
                    "word",
                    TfidfVectorizer(
                        preprocessor=preprocessor,
                        ngram_range=(1, 2),
                        sublinear_tf=True,
                        min_df=min_df,
                        token_pattern=EMOJI_AWARE_TOKEN_PATTERN,
                    ),
                ),
                (
                    "char",
                    TfidfVectorizer(
                        preprocessor=preprocessor,
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        sublinear_tf=True,
                        min_df=max(2, min_df),
                    ),
                ),
            ]
        )

    raise ValueError(
        f"TF-IDF mode không hợp lệ: {mode}. Chọn trong: word12, word12_emoji, char35, word_char."
    )
