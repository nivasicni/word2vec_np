from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator


@dataclass
class SkipGramExample:
    center: int
    context: int


@dataclass
class CBOWExample:
    context: list[int]
    target: int


def iter_skipgram_examples(
    encoded_sentences: list[list[int]],
    window_size: int,
    full_window_only: bool = False,
) -> Iterator[SkipGramExample]:
    """
    Generate skip-gram positive examples (one pair per center–context token).

    If ``full_window_only`` is False, sentence edges are included with shorter windows.
    If True, only centers with a full window on both sides are used (symmetric window).

    CBOW cannot use partial windows here without padding; see ``iter_cbow_examples``.
    """
    for sent in encoded_sentences:
        n = len(sent)

        if full_window_only:
            positions = range(window_size, n - window_size)
        else:
            positions = range(n)

        for i in positions:
            center = sent[i]
            left = i - window_size if full_window_only else max(0, i - window_size)
            right = i + window_size + 1 if full_window_only else min(n, i + window_size + 1)

            for j in range(left, right):
                if j == i:
                    continue
                yield SkipGramExample(center=center, context=sent[j])


def iter_cbow_examples(
    encoded_sentences: list[list[int]],
    window_size: int,
) -> Iterator[CBOWExample]:
    """
    Generate CBOW positive examples.

    Only full windows are used, so each context has fixed size ``2 * window_size`` and
    batching does not require padding.
    """
    for sent in encoded_sentences:
        n = len(sent)
        for i in range(window_size, n - window_size):
            left = i - window_size
            right = i + window_size + 1
            context = [sent[j] for j in range(left, right) if j != i]
            yield CBOWExample(context=context, target=sent[i])