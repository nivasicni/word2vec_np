from __future__ import annotations

import math
from pathlib import Path

import hydra
import numpy as np
from omegaconf import DictConfig, OmegaConf

from config import TrainConfig
from core.word2vec_core import skipgram_ns_minibatch, cbow_ns_minibatch
from data.datasets import load_brown_sentences, load_ag_news_sentences, load_local_text_sentences
from data.examples import (
    SkipGramExample,
    CBOWExample,
    iter_skipgram_examples,
    iter_cbow_examples,
)
from data.samplers import (
    NegativeSampler,
    batch_skipgram_with_negatives,
    batch_cbow_with_negatives,
)
from data.vocab import Vocab, build_vocab, encode_sentences


def train_config_from_hydra(cfg_train: DictConfig) -> TrainConfig:
    d = OmegaConf.to_container(cfg_train, resolve=True)
    return TrainConfig(**d)


def load_sentences(config: TrainConfig) -> list[list[str]]:
    if config.dataset_name == "brown":
        return load_brown_sentences(lowercase=config.lowercase)
    if config.dataset_name == "ag_news":
        return load_ag_news_sentences(lowercase=config.lowercase, split="train")
    if config.dataset_name == "local":
        if config.local_text_path is None:
            raise ValueError("local_text_path must be provided when dataset_name='local'.")
        return load_local_text_sentences(config.local_text_path, lowercase=config.lowercase)

    raise ValueError(f"Unsupported dataset_name: {config.dataset_name}")


def build_positive_examples(
    encoded_sentences: list[list[int]],
    config: TrainConfig,
) -> list[SkipGramExample] | list[CBOWExample]:
    if config.model_type == "skipgram":
        return list(
            iter_skipgram_examples(
                encoded_sentences=encoded_sentences,
                window_size=config.window_size,
                full_window_only=config.skipgram_full_window_only,
            )
        )

    if config.model_type == "cbow":
        return list(
            iter_cbow_examples(
                encoded_sentences=encoded_sentences,
                window_size=config.window_size,
            )
        )

    raise ValueError(f"Unsupported model_type: {config.model_type}")


def iter_batches(examples: list, batch_size: int):
    for start in range(0, len(examples), batch_size):
        yield examples[start : start + batch_size]


def initialize_embeddings(vocab_size: int, embedding_dim: int, init_scale: float, seed: int):
    rng = np.random.default_rng(seed)
    W_in = init_scale * rng.standard_normal((vocab_size, embedding_dim))
    W_out = init_scale * rng.standard_normal((vocab_size, embedding_dim))
    return W_in, W_out


def train_word2vec(config: TrainConfig):
    rng = np.random.default_rng(config.seed)

    print("Loading sentences...")
    sentences = load_sentences(config)
    print(f"Loaded {len(sentences):,} sentences")

    print("Building vocabulary...")
    vocab: Vocab = build_vocab(sentences, min_count=config.min_count)
    encoded_sentences = encode_sentences(sentences, vocab)
    print(f"Vocab size: {vocab.size:,}")
    print(f"Encoded sentences kept: {len(encoded_sentences):,}")

    print("Building positive examples...")
    examples = build_positive_examples(encoded_sentences, config)
    print(f"Positive examples: {len(examples):,}")

    print("Creating negative sampler...")
    negative_sampler = NegativeSampler.from_vocab(
        vocab=vocab,
        exponent=0.75,
        seed=config.seed,
    )

    print("Initializing embeddings...")
    W_in, W_out = initialize_embeddings(
        vocab_size=vocab.size,
        embedding_dim=config.embedding_dim,
        init_scale=config.init_scale,
        seed=config.seed,
    )

    steps_per_epoch = math.ceil(len(examples) / config.batch_size)

    for epoch in range(config.epochs):
        if config.shuffle_examples_each_epoch:
            perm = rng.permutation(len(examples))
            examples = [examples[i] for i in perm]

        epoch_loss_sum = 0.0
        epoch_steps = 0

        print(f"\nEpoch {epoch + 1}/{config.epochs}")

        for step, batch_examples in enumerate(iter_batches(examples, config.batch_size), start=1):
            if config.model_type == "skipgram":
                center_ids, pos_ids, neg_ids = batch_skipgram_with_negatives(
                    examples=batch_examples,
                    negative_sampler=negative_sampler,
                    num_negatives=config.num_negatives,
                )

                loss, dW_in, dW_out = skipgram_ns_minibatch(
                    center_idx=center_ids,
                    pos_idx=pos_ids,
                    neg_idx=neg_ids,
                    W_in=W_in,
                    W_out=W_out,
                )

            elif config.model_type == "cbow":
                context_ids, pos_ids, neg_ids = batch_cbow_with_negatives(
                    examples=batch_examples,
                    negative_sampler=negative_sampler,
                    num_negatives=config.num_negatives,
                )

                loss, dW_in, dW_out = cbow_ns_minibatch(
                    context_idx=context_ids,
                    pos_idx=pos_ids,
                    neg_idx=neg_ids,
                    W_in=W_in,
                    W_out=W_out,
                    average=config.cbow_average,
                )

            else:
                raise ValueError(f"Unsupported model_type: {config.model_type}")

            W_in -= config.learning_rate * dW_in
            W_out -= config.learning_rate * dW_out

            epoch_loss_sum += loss
            epoch_steps += 1

            if step % 100 == 0 or step == steps_per_epoch:
                avg_loss = epoch_loss_sum / epoch_steps
                print(
                    f"  step {step:5d}/{steps_per_epoch} | "
                    f"batch_loss={loss:.4f} | avg_loss={avg_loss:.4f}"
                )

        print(f"Epoch {epoch + 1} average loss: {epoch_loss_sum / epoch_steps:.4f}")

    return {
        "config": config,
        "vocab": vocab,
        "W_in": W_in,
        "W_out": W_out,
    }


def inspect_embeddings(result: dict) -> None:
    from evaluate import print_neighbors, interactive_shell

    vocab = result["vocab"]
    W_in = result["W_in"]
    W_out = result["W_out"]

    print(f"\nVocab size: {vocab.size:,}")
    print(f"W_in shape: {W_in.shape}")

    probe_tokens = ["man", "woman", "time", "world", "government"]
    for token in probe_tokens:
        if token in vocab.token_to_id:
            print_neighbors(
                query_token=token,
                vocab=vocab,
                W_in=W_in,
                W_out=W_out,
                top_k=8,
                mode="input",
            )

    interactive_shell(
        vocab=vocab,
        W_in=W_in,
        W_out=W_out,
        top_k=8,
        mode="input",
    )


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    load_path = cfg.checkpoint.load
    save_path = cfg.checkpoint.save

    if load_path is not None and save_path is not None:
        raise ValueError("Set only one of checkpoint.load or checkpoint.save, not both.")

    if load_path is not None:
        from checkpoint import load_word2vec

        result = load_word2vec(str(load_path))
        print(f"Loaded checkpoint from {load_path}.npz")
    else:
        config = train_config_from_hydra(cfg.train)
        result = train_word2vec(config)
        print("\nTraining finished.")

        if save_path is not None:
            from checkpoint import save_word2vec

            save_path_str = str(save_path)
            save_word2vec(
                save_path_str,
                result["vocab"],
                result["W_in"],
                result["W_out"],
                result["config"],
            )
            stem = Path(save_path_str)
            print(f"Saved checkpoint to {stem.with_suffix('.npz')} and {stem.with_suffix('.meta.json')}")

    inspect_embeddings(result)


if __name__ == "__main__":
    main()