"""Compare float32 vs int8 configurations and render a Markdown report."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .mlp import MLP
from .quantize import QuantizedMLP, quantize_model

CONFIGS = (
    ("int8 per-tensor, min/max", False, "minmax"),
    ("int8 per-channel, min/max", True, "minmax"),
    ("int8 per-channel, p99.9", True, "percentile"),
)


@dataclass
class Result:
    name: str
    accuracy: float
    agreement: float
    logit_mae: float
    flash_bytes: int
    arena_bytes: int


def float_nbytes(model: MLP) -> int:
    return 4 * (model.n_params + model.mean.size + model.std.size)


def evaluate(model: MLP, X_cal, X_test, y_test) -> tuple[list[Result], dict[str, QuantizedMLP]]:
    float_logits = model.forward(X_test)
    float_pred = float_logits.argmax(axis=1)
    widest = max(model.sizes)
    results = [
        Result("float32 reference", float(np.mean(float_pred == y_test)), 1.0, 0.0,
               float_nbytes(model), 2 * 4 * widest)
    ]
    qmodels = {}
    for name, per_channel, calib in CONFIGS:
        q = quantize_model(model, X_cal, per_channel=per_channel, calibration=calib)
        pred = q.predict(X_test)
        results.append(
            Result(
                name,
                float(np.mean(pred == y_test)),
                float(np.mean(pred == float_pred)),
                float(np.mean(np.abs(q.logits(X_test) - float_logits))),
                q.nbytes,
                q.arena_bytes,
            )
        )
        qmodels[name] = q
    return results, qmodels


def confusion_matrix(y_true, y_pred, n_classes: int) -> np.ndarray:
    cm = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def render_markdown(results: list[Result], model: MLP, cm: np.ndarray, class_names, best: str) -> str:
    ref = results[0].flash_bytes
    lines = [
        "# tinyml-int8-quantizer report",
        "",
        f"Model: MLP {' → '.join(map(str, model.sizes))} ({model.n_params} parameters)",
        "",
        "| Configuration | Test accuracy | Top-1 agreement vs float | Logit MAE | Flash (bytes) | Size vs float | RAM arena (bytes) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.name} | {r.accuracy:.2%} | {r.agreement:.2%} | {r.logit_mae:.4f} | "
            f"{r.flash_bytes} | {r.flash_bytes / ref:.0%} | {r.arena_bytes} |"
        )
    lines += ["", f"## Confusion matrix: {best}", "", "| true \\ pred | " + " | ".join(class_names) + " |",
              "|---|" + "---:|" * len(class_names)]
    for name, row in zip(class_names, cm):
        lines.append(f"| {name} | " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(lines) + "\n"
