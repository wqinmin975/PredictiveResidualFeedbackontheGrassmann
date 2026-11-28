"""
Manifold-PatchTST: Time-Series Patch Transformer for Tangent-Space CSI.

The model operates on the tangent-space representation of Grassmann points.
For each time step, the tangent vector tau_t (N x r complex) is flattened
into a real feature vector of dimension 2 * N * r (real + imaginary parts).

PatchTST divides the input sequence into patches, feeds them through a
Transformer encoder, and predicts the next-step tangent vector. The output
is then mapped back to the Grassmann manifold via the exponential map.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# PatchTST building blocks
# ---------------------------------------------------------------------------

class PatchEmbedding(nn.Module):
    """Patch + position embedding for a 1D time series.

    Input shape : (batch, seq_len, n_features)
    Patches     : (batch, n_patches, d_model)
    """

    def __init__(
        self,
        n_features: int,
        patch_len: int = 4,
        stride: int = 4,
        d_model: int = 64,
    ):
        super().__init__()
        self.patch_len = patch_len
        self.stride = stride
        self.n_features = n_features
        self.linear = nn.Linear(patch_len * n_features, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        B, L, F = x.shape
        n_patches = (L - self.patch_len) // self.stride + 1
        # Unfold into patches
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)
        # patches: (B, n_patches, F, patch_len)
        patches = patches.permute(0, 1, 3, 2).reshape(B, n_patches, -1)
        # (B, n_patches, patch_len * F)
        return self.linear(patches)


class PatchTST(nn.Module):
    """Minimal Patch Time-Series Transformer for next-step prediction.

    Parameters
    ----------
    n_features : int
        Dimension of the flattened tangent vector per time step.
    seq_len : int
        Input history length (number of past snapshots).
    patch_len : int
        Patch length.
    stride : int
        Patch stride.
    d_model : int
        Transformer model dimension.
    n_heads : int
        Number of attention heads.
    n_layers : int
        Number of Transformer encoder layers.
    d_ff : int
        Feed-forward dimension.
    dropout : float
        Dropout rate.
    pred_len : int
        Number of future steps to predict (default 1).
    """

    def __init__(
        self,
        n_features: int,
        seq_len: int = 20,
        patch_len: int = 4,
        stride: int = 4,
        d_model: int = 64,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 128,
        dropout: float = 0.1,
        pred_len: int = 1,
    ):
        super().__init__()
        self.n_features = n_features
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride

        self.patch_embed = PatchEmbedding(n_features, patch_len, stride, d_model)
        n_patches = (seq_len - patch_len) // stride + 1

        self.pos_embed = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Linear(d_model * n_patches, pred_len * n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Parameters
        ----------
        x : (batch, seq_len, n_features)

        Returns
        -------
        pred : (batch, pred_len * n_features)
            Flattened predicted tangent vector.
        """
        B = x.shape[0]
        patches = self.patch_embed(x)          # (B, n_patches, d_model)
        patches = patches + self.pos_embed
        enc = self.encoder(patches)            # (B, n_patches, d_model)
        enc = enc.reshape(B, -1)                # (B, n_patches * d_model)
        out = self.head(enc)                    # (B, pred_len * n_features)
        return out


# ---------------------------------------------------------------------------
# Data preparation helpers
# ---------------------------------------------------------------------------

def tangent_to_flat(tau: np.ndarray) -> np.ndarray:
    """Flatten a complex tangent vector (N, r) to real vector of size 2*N*r.

    Order: [real entries row-major, imaginary entries row-major].
    """
    return np.concatenate([tau.real.flatten(), tau.imag.flatten()], axis=0)


def flat_to_tangent(vec: np.ndarray, N: int, r: int) -> np.ndarray:
    """Inverse of tangent_to_flat."""
    half = N * r
    real = vec[:half].reshape(N, r)
    imag = vec[half:].reshape(N, r)
    return real + 1j * imag


def build_sequences(
    tangent_flat: np.ndarray,
    seq_len: int,
    pred_len: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, Y) windows from a sequence of flattened tangent vectors.

    Parameters
    ----------
    tangent_flat : (T, D) array, where D = 2*N*r.
    seq_len : history length.
    pred_len : prediction horizon.

    Returns
    -------
    X : (n_samples, seq_len, D)
    Y : (n_samples, pred_len * D)
    """
    T, D = tangent_flat.shape
    X, Y = [], []
    for i in range(T - seq_len - pred_len + 1):
        X.append(tangent_flat[i : i + seq_len])
        Y.append(tangent_flat[i + seq_len : i + seq_len + pred_len].flatten())
    return np.array(X), np.array(Y)
#（注：内容由AI生成）
