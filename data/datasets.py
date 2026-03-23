from __future__ import annotations

import string
from typing import Iterable, List

# Strip after whitespace split so "time," / "time." / "(time)" → "time".
_LEADING_TRAILING_PUNCT = string.punctuation


def normalize_token(token: str, lowercase: bool = True) -> str:
    token = token.strip().strip(_LEADING_TRAILING_PUNCT)
    if lowercase:
        token = token.lower()
    return token


def filter_sentence(tokens: Iterable[str], lowercase: bool = True) -> List[str]:
    cleaned = [normalize_token(tok, lowercase=lowercase) for tok in tokens]
    cleaned = [tok for tok in cleaned if tok]
    return cleaned


def load_brown_sentences(lowercase: bool = True) -> list[list[str]]:
    """
    Load sentence-tokenized text from the NLTK Brown corpus.
    python -m nltk.downloader brown
    """
    from nltk.corpus import brown

    sentences: list[list[str]] = []
    for sent in brown.sents():
        cleaned = filter_sentence(sent, lowercase=lowercase)
        if len(cleaned) >= 2:
            sentences.append(cleaned)
    return sentences


def load_ag_news_sentences(lowercase: bool = True, split: str = "train") -> list[list[str]]:
    """
    Load AG News via Hugging Face datasets.

    Requirements:
        pip install datasets
    """
    from datasets import load_dataset

    ds = load_dataset("ag_news", split=split)
    sentences: list[list[str]] = []

    for row in ds:
        text = str(row["text"]).strip()
        if not text:
            continue

        tokens = text.split()
        cleaned = filter_sentence(tokens, lowercase=lowercase)
        if len(cleaned) >= 2:
            sentences.append(cleaned)

    return sentences


def load_local_text_sentences(path: str, lowercase: bool = True) -> list[list[str]]:
    """
    Very simple local-text loader:
    one line = one sentence/document chunk.
    """
    sentences: list[list[str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            cleaned = filter_sentence(tokens, lowercase=lowercase)
            if len(cleaned) >= 2:
                sentences.append(cleaned)
    return sentences