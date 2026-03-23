from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from data.examples import SkipGramExample, CBOWExample
from data.vocab import Vocab, PAD_TOKEN


def build_negative_sampling_distribution(
    vocab: Vocab,
    exponent: float = 0.75,
    exclude_tokens: Sequence[str] = (PAD_TOKEN,),
) -> np.ndarray:
    """
    Build p(w) ∝ count(w)^exponent as a probability vector over vocab ids.
    """
    counts = np.zeros(vocab.size, dtype=np.float64)
    excluded = set(exclude_tokens)

    for idx, token in enumerate(vocab.id_to_token):
        if token in excluded:
            counts[idx] = 0.0
        else:
            counts[idx] = float(vocab.counts.get(token, 0))

    smoothed = counts ** exponent
    total = smoothed.sum()
    if total <= 0:
        raise ValueError("Negative-sampling distribution has zero total mass.")

    return smoothed / total


@dataclass
class NegativeSampler:
    probs: np.ndarray
    rng: np.random.Generator

    @classmethod
    def from_vocab(
        cls,
        vocab: Vocab,
        exponent: float = 0.75,
        exclude_tokens: Sequence[str] = (PAD_TOKEN,),
        seed: int | None = None,
    ) -> "NegativeSampler":
        probs = build_negative_sampling_distribution(
            vocab=vocab,
            exponent=exponent,
            exclude_tokens=exclude_tokens,
        )
        rng = np.random.default_rng(seed)
        return cls(probs=probs, rng=rng)

    def sample(self, num_samples: int) -> np.ndarray:
        vocab_size = self.probs.shape[0]
        return self.rng.choice(vocab_size, size=num_samples, replace=True, p=self.probs)

    def sample_negatives_for_target(
        self,
        target_id: int,
        num_negatives: int,
        forbid_target: bool = True,
    ) -> np.ndarray:
        negatives = self.sample(num_negatives)

        if not forbid_target:
            return negatives

        while True:
            mask = negatives == target_id
            if not np.any(mask):
                return negatives
            negatives[mask] = self.sample(int(mask.sum()))

    def sample_negatives_for_targets(
        self,
        target_ids: np.ndarray,
        num_negatives: int,
        forbid_targets: bool = True,
    ) -> np.ndarray:
        target_ids = np.asarray(target_ids, dtype=np.int64)
        batch_size = target_ids.shape[0]

        neg_ids = self.sample(batch_size * num_negatives).reshape(batch_size, num_negatives)

        if not forbid_targets:
            return neg_ids

        while True:
            mask = neg_ids == target_ids[:, None]
            if not np.any(mask):
                return neg_ids
            neg_ids[mask] = self.sample(int(mask.sum()))


def batch_skipgram_with_negatives(
    examples: list[SkipGramExample],
    negative_sampler: NegativeSampler,
    num_negatives: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center_ids = np.array([ex.center for ex in examples], dtype=np.int64)
    pos_ids = np.array([ex.context for ex in examples], dtype=np.int64)
    neg_ids = negative_sampler.sample_negatives_for_targets(
        target_ids=pos_ids,
        num_negatives=num_negatives,
        forbid_targets=True,
    )
    return center_ids, pos_ids, neg_ids


def batch_cbow_with_negatives(
    examples: list[CBOWExample],
    negative_sampler: NegativeSampler,
    num_negatives: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    context_ids = np.array([ex.context for ex in examples], dtype=np.int64)
    pos_ids = np.array([ex.target for ex in examples], dtype=np.int64)
    neg_ids = negative_sampler.sample_negatives_for_targets(
        target_ids=pos_ids,
        num_negatives=num_negatives,
        forbid_targets=True,
    )
    return context_ids, pos_ids, neg_ids