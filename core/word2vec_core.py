from __future__ import annotations

import numpy as np


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def skipgram_ns_minibatch(
    center_idx: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    W_in: np.ndarray,
    W_out: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    center_idx : (B,)
    pos_idx    : (B,)
    neg_idx    : (B, K)
    W_in       : (V, D)
    W_out      : (V, D)
    """
    batch_size = center_idx.shape[0]
    emb_dim = W_in.shape[1]

    h = W_in[center_idx]                  # (B, D)
    pos_u = W_out[pos_idx]                # (B, D)
    neg_u = W_out[neg_idx]                # (B, K, D)

    pos_scores = np.sum(h * pos_u, axis=1)                    # (B,)
    neg_scores = np.sum(neg_u * h[:, None, :], axis=2)        # (B, K)

    pos_sig = sigmoid(pos_scores)
    neg_sig = sigmoid(neg_scores)

    loss = -np.sum(np.log(pos_sig + 1e-12)) \
           -np.sum(np.log(sigmoid(-neg_scores) + 1e-12))

    g_pos = pos_sig - 1.0                                      # (B,)
    g_neg = neg_sig                                            # (B, K)

    grad_h = g_pos[:, None] * pos_u + np.sum(g_neg[:, :, None] * neg_u, axis=1)
    grad_pos_u = g_pos[:, None] * h
    grad_neg_u = g_neg[:, :, None] * h[:, None, :]

    dW_in = np.zeros_like(W_in)
    dW_out = np.zeros_like(W_out)

    np.add.at(dW_in, center_idx, grad_h)
    np.add.at(dW_out, pos_idx, grad_pos_u)
    np.add.at(dW_out, neg_idx.reshape(-1), grad_neg_u.reshape(-1, emb_dim))

    return loss / batch_size, dW_in, dW_out


def cbow_ns_minibatch(
    context_idx: np.ndarray,
    pos_idx: np.ndarray,
    neg_idx: np.ndarray,
    W_in: np.ndarray,
    W_out: np.ndarray,
    average: bool = True,
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    context_idx : (B, M)
    pos_idx     : (B,)
    neg_idx     : (B, K)
    W_in        : (V, D)
    W_out       : (V, D)
    """
    batch_size, context_len = context_idx.shape
    emb_dim = W_in.shape[1]

    context_vecs = W_in[context_idx]       # (B, M, D)

    if average:
        h = context_vecs.mean(axis=1)      # (B, D)
        scale = 1.0 / context_len
    else:
        h = context_vecs.sum(axis=1)       # (B, D)
        scale = 1.0

    pos_u = W_out[pos_idx]                 # (B, D)
    neg_u = W_out[neg_idx]                 # (B, K, D)

    pos_scores = np.sum(h * pos_u, axis=1)
    neg_scores = np.sum(neg_u * h[:, None, :], axis=2)

    pos_sig = sigmoid(pos_scores)
    neg_sig = sigmoid(neg_scores)

    loss = -np.sum(np.log(pos_sig + 1e-12)) \
           -np.sum(np.log(sigmoid(-neg_scores) + 1e-12))

    g_pos = pos_sig - 1.0
    g_neg = neg_sig

    grad_h = g_pos[:, None] * pos_u + np.sum(g_neg[:, :, None] * neg_u, axis=1)
    grad_pos_u = g_pos[:, None] * h
    grad_neg_u = g_neg[:, :, None] * h[:, None, :]

    per_context_grad = scale * grad_h[:, None, :]   # (B, 1, D)
    per_context_grad = np.broadcast_to(per_context_grad, (batch_size, context_len, emb_dim))

    dW_in = np.zeros_like(W_in)
    dW_out = np.zeros_like(W_out)

    np.add.at(dW_in, context_idx.reshape(-1), per_context_grad.reshape(-1, emb_dim))
    np.add.at(dW_out, pos_idx, grad_pos_u)
    np.add.at(dW_out, neg_idx.reshape(-1), grad_neg_u.reshape(-1, emb_dim))

    return loss / batch_size, dW_in, dW_out