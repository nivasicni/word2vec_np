from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelType = Literal["skipgram", "cbow"]
DatasetType = Literal["brown", "ag_news", "local"]


@dataclass
class TrainConfig:
    model_type: ModelType = "cbow"
    dataset_name: DatasetType = "brown"
    local_text_path: str | None = None

    lowercase: bool = True
    min_count: int = 5
    window_size: int = 2
    embedding_dim: int = 50
    num_negatives: int = 5
    batch_size: int = 256
    epochs: int = 2
    learning_rate: float = 0.05
    seed: int = 42

    cbow_average: bool = True
    # Skip-gram only: CBOW always uses full windows (fixed context length for batching).
    skipgram_full_window_only: bool = False

    init_scale: float = 0.01
    shuffle_examples_each_epoch: bool = True
