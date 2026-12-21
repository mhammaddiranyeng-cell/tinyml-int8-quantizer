"""A small NumPy-only multilayer perceptron (float32 reference model)."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class MLP:
    """Dense ReLU network with softmax output, trained with Adam.

    Weights are stored as ``(out_features, in_features)`` so that per-channel
    quantisation is simply per-row. Input standardisation (mean/std) is part of
    the model so it can be exported to the microcontroller too.
    """

    def __init__(self, sizes: list[int], seed: int = 0):
        if len(sizes) < 2:
            raise ValueError("need at least input and output sizes")
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.weights = [
            (rng.standard_normal((o, i)) * np.sqrt(2.0 / i)).astype(np.float32)
            for i, o in zip(sizes[:-1], sizes[1:])
        ]
        self.biases = [np.zeros(o, dtype=np.float32) for o in sizes[1:]]
        self.mean = np.zeros(sizes[0], dtype=np.float32)
        self.std = np.ones(sizes[0], dtype=np.float32)

    # ------------------------------------------------------------------ forward
    def normalize(self, X: np.ndarray) -> np.ndarray:
        return ((np.asarray(X, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def forward(self, X: np.ndarray, return_activations: bool = False):
        """Return logits; optionally also the list [input, layer1_out, ...]."""
        h = self.normalize(X)
        acts = [h]
        last = len(self.weights) - 1
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            h = h @ W.T + b
            if k != last:
                h = np.maximum(h, 0.0)
            acts.append(h)
        return (h, acts) if return_activations else h

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.forward(X), axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    @property
    def n_params(self) -> int:
        return sum(W.size + b.size for W, b in zip(self.weights, self.biases))

    # ----------------------------------------------------------------- training
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        epochs: int = 60,
        lr: float = 0.01,
        batch_size: int = 32,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> list[float]:
        """Train with mini-batch Adam on cross-entropy. Returns per-epoch loss."""
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        rng = np.random.default_rng(seed)
        params = self.weights + self.biases
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        b1, b2, eps, step = 0.9, 0.999, 1e-8, 0
        n_layers = len(self.weights)
        history = []
        for _ in range(epochs):
            order = rng.permutation(len(y))
            epoch_loss = 0.0
            for start in range(0, len(y), batch_size):
                idx = order[start : start + batch_size]
                logits, acts = self.forward(X[idx], return_activations=True)
                z = logits - logits.max(axis=1, keepdims=True)
                p = np.exp(z)
                p /= p.sum(axis=1, keepdims=True)
                epoch_loss += float(-np.log(p[np.arange(len(idx)), y[idx]] + 1e-12).sum())
                grad = p
                grad[np.arange(len(idx)), y[idx]] -= 1.0
                grad /= len(idx)
                gW, gb = [None] * n_layers, [None] * n_layers
                for k in range(n_layers - 1, -1, -1):
                    gW[k] = grad.T @ acts[k] + weight_decay * self.weights[k]
                    gb[k] = grad.sum(axis=0)
                    if k > 0:
                        grad = (grad @ self.weights[k]) * (acts[k] > 0)
                step += 1
                for j, g in enumerate(gW + gb):
                    m[j] = b1 * m[j] + (1 - b1) * g
                    v[j] = b2 * v[j] + (1 - b2) * g * g
                    mh = m[j] / (1 - b1**step)
                    vh = v[j] / (1 - b2**step)
                    params[j] -= (lr * mh / (np.sqrt(vh) + eps)).astype(np.float32)
            history.append(epoch_loss / len(y))
        return history

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path) -> None:
        arrays = {"sizes": np.asarray(self.sizes), "mean": self.mean, "std": self.std}
        for k, (W, b) in enumerate(zip(self.weights, self.biases)):
            arrays[f"W{k}"] = W
            arrays[f"b{k}"] = b
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> "MLP":
        data = np.load(path)
        model = cls([int(s) for s in data["sizes"]])
        model.weights = [data[f"W{k}"] for k in range(len(model.weights))]
        model.biases = [data[f"b{k}"] for k in range(len(model.biases))]
        model.mean, model.std = data["mean"], data["std"]
        return model
