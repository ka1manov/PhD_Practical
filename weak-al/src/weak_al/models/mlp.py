"""Small MLP classifier with optional MC-Dropout inference."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from typing import Optional


def _default_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


class MLP(nn.Module):
    """3-layer MLP with ReLU activations and Dropout.

    Architecture: Linear(input_dim, 256) -> ReLU -> Dropout(0.3)
                  -> Linear(256, 128) -> ReLU -> Dropout(0.3)
                  -> Linear(128, num_classes)
    """

    def __init__(
        self,
        input_dim: int = 384,
        hidden_dim: int = 256,
        num_classes: int = 2,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def penultimate(self, x: torch.Tensor) -> torch.Tensor:
        """Return the pre-logit activation (output of second Dropout)."""
        # Run through all layers except the last linear
        h = x
        for layer in list(self.net.children())[:-1]:
            h = layer(h)
        return h


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    num_classes: int,
    epochs: int = 50,
    lr: float = 1e-3,
    batch_size: int = 64,
    device: Optional[str] = None,
    seed: int = 0,
) -> MLP:
    """Train an MLP classifier and return it in eval mode.

    Parameters
    ----------
    X_train : ndarray of shape (N, D)
    y_train : ndarray of shape (N,) — integer class labels
    num_classes : int
    epochs : int
    lr : float — Adam learning rate
    batch_size : int
    device : str | None — inferred automatically if None
    seed : int — torch manual seed for reproducibility

    Returns
    -------
    Trained MLP (eval mode).
    """
    if device is None:
        device = _default_device()

    torch.manual_seed(seed)
    model = MLP(input_dim=X_train.shape[1], num_classes=num_classes).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    X_t = torch.tensor(X_train, dtype=torch.float32)
    y_t = torch.tensor(y_train, dtype=torch.long)
    dataset = torch.utils.data.TensorDataset(X_t, y_t)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            criterion(model(xb), yb).backward()
            optimizer.step()

    model.eval()
    return model


def predict_proba(
    model: MLP,
    X: np.ndarray,
    batch_size: int = 256,
    device: Optional[str] = None,
) -> np.ndarray:
    """Return softmax probability matrix of shape (N, C)."""
    if device is None:
        device = str(next(model.parameters()).device)
    model.eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32).to(device)
            logits = model(xb)
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return np.concatenate(probs, axis=0)


def predict_proba_mc(
    model: MLP,
    X: np.ndarray,
    T: int = 20,
    batch_size: int = 256,
    device: Optional[str] = None,
) -> np.ndarray:
    """MC-Dropout forward passes.

    Parameters
    ----------
    T : int — number of stochastic forward passes.

    Returns
    -------
    ndarray of shape (T, N, C) — stochastic softmax samples.
    """
    if device is None:
        device = str(next(model.parameters()).device)

    model.train()  # keep Dropout active
    all_probs = []
    with torch.no_grad():
        for _ in range(T):
            probs = []
            for i in range(0, len(X), batch_size):
                xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32).to(device)
                logits = model(xb)
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
            all_probs.append(np.concatenate(probs, axis=0))

    model.eval()
    return np.stack(all_probs, axis=0)  # (T, N, C)


def get_penultimate_features(
    model: MLP,
    X: np.ndarray,
    batch_size: int = 256,
    device: Optional[str] = None,
) -> np.ndarray:
    """Extract penultimate layer activations; shape (N, 128)."""
    if device is None:
        device = str(next(model.parameters()).device)
    model.eval()
    feats = []
    with torch.no_grad():
        for i in range(0, len(X), batch_size):
            xb = torch.tensor(X[i : i + batch_size], dtype=torch.float32).to(device)
            h = model.penultimate(xb)
            feats.append(h.cpu().numpy())
    return np.concatenate(feats, axis=0)
