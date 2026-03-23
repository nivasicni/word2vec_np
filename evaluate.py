from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from data.vocab import Vocab


EmbeddingMode = Literal["input", "output", "sum"]


@dataclass
class NeighborResult:
    token: str
    score: float


def get_embedding_matrix(
    W_in: np.ndarray,
    W_out: np.ndarray,
    mode: EmbeddingMode = "input",
) -> np.ndarray:
    """
    Choose which embedding representation to evaluate.
    """
    if mode == "input":
        return W_in
    if mode == "output":
        return W_out
    if mode == "sum":
        return W_in + W_out

    raise ValueError(f"Unsupported embedding mode: {mode}")


def l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Normalize each row to unit L2 norm.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, eps)
    return matrix / norms


def cosine_nearest_neighbors(
    query_token: str,
    vocab: Vocab,
    W_in: np.ndarray,
    W_out: np.ndarray,
    top_k: int = 10,
    mode: EmbeddingMode = "input",
    exclude_query: bool = True,
) -> list[NeighborResult]:
    """
    Return cosine nearest neighbors for a token.
    """
    if query_token not in vocab.token_to_id:
        raise ValueError(f"Token '{query_token}' is not in the vocabulary.")

    embeddings = get_embedding_matrix(W_in, W_out, mode=mode)
    normed = l2_normalize_rows(embeddings)

    query_id = vocab.token_to_id[query_token]
    query_vec = normed[query_id]              # (D,)
    sims = normed @ query_vec                 # (V,)

    if exclude_query:
        sims[query_id] = -np.inf

    top_ids = np.argsort(-sims)[:top_k]

    return [
        NeighborResult(token=vocab.decode_id(int(idx)), score=float(sims[idx]))
        for idx in top_ids
    ]


def print_neighbors(
    query_token: str,
    vocab: Vocab,
    W_in: np.ndarray,
    W_out: np.ndarray,
    top_k: int = 10,
    mode: EmbeddingMode = "input",
) -> None:
    """
    Pretty-print nearest neighbors.
    """
    neighbors = cosine_nearest_neighbors(
        query_token=query_token,
        vocab=vocab,
        W_in=W_in,
        W_out=W_out,
        top_k=top_k,
        mode=mode,
        exclude_query=True,
    )

    print(f"\nNearest neighbors for '{query_token}' [mode={mode}]:")
    for rank, item in enumerate(neighbors, start=1):
        print(f"{rank:2d}. {item.token:20s}  cosine={item.score:.4f}")


def interactive_shell(
    vocab: Vocab,
    W_in: np.ndarray,
    W_out: np.ndarray,
    top_k: int = 10,
    mode: EmbeddingMode = "input",
) -> None:
    """
    Tiny interactive prompt for inspecting nearest neighbors.
    """
    print("\nType a word to inspect nearest neighbors.")
    print("Type ':quit' to exit.\n")

    while True:
        query = input("query> ").strip()
        if not query:
            continue
        if query == ":quit":
            break

        if query not in vocab.token_to_id:
            print(f"'{query}' is not in the vocabulary.")
            continue

        print_neighbors(
            query_token=query,
            vocab=vocab,
            W_in=W_in,
            W_out=W_out,
            top_k=top_k,
            mode=mode,
        )