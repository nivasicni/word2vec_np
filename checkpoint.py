from __future__ import annotations

import json
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

from config import TrainConfig
from data.vocab import PAD_TOKEN, UNK_TOKEN, Vocab


def _vocab_to_json(vocab: Vocab) -> dict[str, Any]:
    return {
        "id_to_token": vocab.id_to_token,
        "counts": vocab.counts,
        "pad_token": vocab.pad_token,
        "unk_token": vocab.unk_token,
    }


def _vocab_from_json(data: dict[str, Any]) -> Vocab:
    id_to_token = data["id_to_token"]
    token_to_id = {tok: i for i, tok in enumerate(id_to_token)}
    return Vocab(
        token_to_id=token_to_id,
        id_to_token=id_to_token,
        counts=data["counts"],
        pad_token=data.get("pad_token", PAD_TOKEN),
        unk_token=data.get("unk_token", UNK_TOKEN),
    )


def _config_to_json(config: TrainConfig | None) -> dict[str, Any] | None:
    if config is None:
        return None
    return asdict(config)


def _config_from_json(data: dict[str, Any] | None) -> TrainConfig | None:
    if data is None:
        return None
    names = {f.name for f in fields(TrainConfig)}
    kwargs = {k: v for k, v in data.items() if k in names}
    return TrainConfig(**kwargs)


def save_word2vec(
    path_stem: str | Path,
    vocab: Vocab,
    W_in: np.ndarray,
    W_out: np.ndarray,
    config: TrainConfig | None = None,
) -> None:
    """
    Write embeddings to ``{path_stem}.npz`` and vocab + training config to
    ``{path_stem}.meta.json``. ``path_stem`` should have no extension.
    """
    stem = Path(path_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)

    npz_path = stem.with_suffix(".npz")
    meta_path = stem.with_suffix(".meta.json")

    np.savez_compressed(npz_path, W_in=W_in, W_out=W_out)

    meta = {
        "format_version": 1,
        "vocab": _vocab_to_json(vocab),
        "config": _config_to_json(config),
    }
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def load_word2vec(path_stem: str | Path) -> dict[str, Any]:
    """
    Load checkpoint written by ``save_word2vec``. Returns the same keys as
    ``train_word2vec``: config, vocab, W_in, W_out.
    """
    stem = Path(path_stem)
    npz_path = stem.with_suffix(".npz")
    meta_path = stem.with_suffix(".meta.json")

    if not npz_path.is_file():
        raise FileNotFoundError(f"Missing embeddings file: {npz_path}")
    if not meta_path.is_file():
        raise FileNotFoundError(f"Missing metadata file: {meta_path}")

    with np.load(npz_path) as z:
        W_in = np.asarray(z["W_in"])
        W_out = np.asarray(z["W_out"])

    with meta_path.open(encoding="utf-8") as f:
        meta = json.load(f)

    vocab = _vocab_from_json(meta["vocab"])
    config = _config_from_json(meta.get("config"))

    return {
        "config": config,
        "vocab": vocab,
        "W_in": W_in,
        "W_out": W_out,
    }
