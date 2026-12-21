"""Post-training int8 quantisation with integer-only inference.

The arithmetic follows the TFLite / CMSIS-NN int8 scheme:

* activations: asymmetric int8, ``real = scale * (q - zero_point)``
* weights:     symmetric int8 (zero_point = 0), per-tensor or per-channel
* biases:      int32 with scale ``input_scale * weight_scale``
* requantise:  int32 accumulator * fixed-point multiplier (Q31) + shift

Everything in :meth:`QuantizedMLP.infer_int8` is integer arithmetic, so the
exported C code reproduces it bit-for-bit on a microcontroller.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .mlp import MLP

INT8_MIN, INT8_MAX = -128, 127
INT32_MIN, INT32_MAX = -(2**31), 2**31 - 1


# ---------------------------------------------------------------- tensors
def asymmetric_params(rmin: float, rmax: float) -> tuple[float, int]:
    """Scale/zero-point for an int8 range that always represents 0.0 exactly."""
    rmin, rmax = min(float(rmin), 0.0), max(float(rmax), 0.0)
    if rmax == rmin:
        return 1.0, 0
    scale = (rmax - rmin) / (INT8_MAX - INT8_MIN)
    zero_point = int(np.clip(round(INT8_MIN - rmin / scale), INT8_MIN, INT8_MAX))
    return scale, zero_point


def quantize(x: np.ndarray, scale: float, zero_point: int) -> np.ndarray:
    """Round half up (same as the C ``floorf(x + 0.5f)``) and saturate."""
    q = np.floor(np.asarray(x, dtype=np.float32) / np.float32(scale) + np.float32(0.5)) + zero_point
    return np.clip(q, INT8_MIN, INT8_MAX).astype(np.int8)


def dequantize(q: np.ndarray, scale, zero_point) -> np.ndarray:
    return (np.asarray(q, dtype=np.float32) - zero_point) * np.asarray(scale, dtype=np.float32)


def quantize_weights(W: np.ndarray, per_channel: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric int8 weights in [-127, 127]; returns (q, scales[out])."""
    W = np.asarray(W, dtype=np.float32)
    if per_channel:
        max_abs = np.abs(W).max(axis=1)
    else:
        max_abs = np.full(W.shape[0], np.abs(W).max())
    scales = np.where(max_abs > 0, max_abs / 127.0, 1.0).astype(np.float64)
    q = np.clip(np.round(W / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


# ------------------------------------------------------------ fixed point
def quantize_multiplier(real: float) -> tuple[int, int]:
    """Encode ``real`` as ``m0 * 2**(shift - 31)`` with m0 a Q31 int in [2^30, 2^31)."""
    if real <= 0:
        return 0, 0
    mantissa, shift = math.frexp(real)
    m0 = int(round(mantissa * (1 << 31)))
    if m0 == 1 << 31:
        m0 //= 2
        shift += 1
    if shift < -31:
        return 0, 0
    return m0, shift


def multiply_by_quantized_multiplier(acc, m0, shift) -> np.ndarray:
    """Vectorised gemmlowp ``SaturatingRoundingDoublingHighMul`` + rounding shift."""
    acc = np.asarray(acc, dtype=np.int64)
    m0 = np.asarray(m0, dtype=np.int64)
    shift = np.asarray(shift, dtype=np.int64)
    left = np.maximum(shift, 0)
    right = np.maximum(-shift, 0)
    a = np.clip(acc * np.left_shift(np.int64(1), left), INT32_MIN, INT32_MAX)
    ab = a * m0
    t = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    x = np.where(t >= 0, t >> 31, -((-t) >> 31))  # C integer division truncates to zero
    mask = np.left_shift(np.int64(1), right) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (x < 0)
    return (x >> right) + (remainder > threshold)


# ------------------------------------------------------------------ model
@dataclass
class QuantizedLayer:
    weights: np.ndarray      # int8 (out, in)
    bias: np.ndarray         # int32 (out,)
    multiplier: np.ndarray   # int32 (out,) Q31
    shift: np.ndarray        # int32 (out,)
    input_zero_point: int
    output_scale: float
    output_zero_point: int
    relu: bool
    weight_scales: np.ndarray = field(repr=False)


@dataclass
class QuantizedMLP:
    mean: np.ndarray
    std: np.ndarray
    input_scale: float
    input_zero_point: int
    layers: list[QuantizedLayer]
    per_channel: bool
    calibration: str

    @property
    def output_scale(self) -> float:
        return self.layers[-1].output_scale

    @property
    def output_zero_point(self) -> int:
        return self.layers[-1].output_zero_point

    def quantize_input(self, X: np.ndarray) -> np.ndarray:
        Xn = (np.asarray(X, dtype=np.float32) - self.mean) / self.std
        return quantize(Xn, self.input_scale, self.input_zero_point)

    def infer_int8(self, q_in: np.ndarray) -> np.ndarray:
        """Integer-only forward pass: int8 in -> int8 logits out."""
        h = np.asarray(q_in, dtype=np.int64)
        for layer in self.layers:
            acc = (h - layer.input_zero_point) @ layer.weights.astype(np.int64).T + layer.bias
            out = multiply_by_quantized_multiplier(acc, layer.multiplier, layer.shift)
            out += layer.output_zero_point
            low = layer.output_zero_point if layer.relu else INT8_MIN
            h = np.clip(out, low, INT8_MAX)
        return h.astype(np.int8)

    def logits(self, X: np.ndarray) -> np.ndarray:
        q = self.infer_int8(self.quantize_input(X))
        return dequantize(q, self.output_scale, self.output_zero_point)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.infer_int8(self.quantize_input(X)), axis=1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return float(np.mean(self.predict(X) == y))

    @property
    def nbytes(self) -> int:
        """Flash footprint: int8 weights, int32 bias/multiplier, int8 shift, float norm."""
        total = 4 * (self.mean.size + self.std.size)
        for layer in self.layers:
            total += layer.weights.size + 4 * layer.bias.size + 4 * layer.multiplier.size + layer.shift.size
        return total

    @property
    def arena_bytes(self) -> int:
        """RAM needed for two ping-pong int8 activation buffers."""
        widths = [self.layers[0].weights.shape[1]] + [lay.weights.shape[0] for lay in self.layers]
        return 2 * max(widths)


def calibrate(model: MLP, X_cal: np.ndarray, method: str = "minmax", percentile: float = 99.9):
    """Return (rmin, rmax) for the network input and every layer output."""
    if method not in {"minmax", "percentile"}:
        raise ValueError(f"unknown calibration method: {method}")
    _, acts = model.forward(X_cal, return_activations=True)
    ranges = []
    for a in acts:
        if method == "minmax":
            ranges.append((float(a.min()), float(a.max())))
        else:
            ranges.append((float(np.percentile(a, 100 - percentile)), float(np.percentile(a, percentile))))
    return ranges


def quantize_model(
    model: MLP,
    X_cal: np.ndarray,
    per_channel: bool = True,
    calibration: str = "minmax",
    percentile: float = 99.9,
) -> QuantizedMLP:
    """Post-training quantisation of ``model`` using ``X_cal`` as calibration data."""
    ranges = calibrate(model, X_cal, calibration, percentile)
    in_scale, in_zp = asymmetric_params(*ranges[0])
    layers = []
    last = len(model.weights) - 1
    for k, (W, b) in enumerate(zip(model.weights, model.biases)):
        out_scale, out_zp = asymmetric_params(*ranges[k + 1])
        w_q, w_scales = quantize_weights(W, per_channel)
        bias_scale = in_scale * w_scales
        b_q = np.clip(np.round(b / bias_scale), INT32_MIN + 1, INT32_MAX).astype(np.int32)
        mults = [quantize_multiplier(in_scale * ws / out_scale) for ws in w_scales]
        layers.append(
            QuantizedLayer(
                weights=w_q,
                bias=b_q,
                multiplier=np.array([m for m, _ in mults], dtype=np.int32),
                shift=np.array([s for _, s in mults], dtype=np.int32),
                input_zero_point=in_zp,
                output_scale=out_scale,
                output_zero_point=out_zp,
                relu=k != last,
                weight_scales=w_scales,
            )
        )
        in_scale, in_zp = out_scale, out_zp
    first_scale, first_zp = asymmetric_params(*ranges[0])
    return QuantizedMLP(
        mean=model.mean.astype(np.float32),
        std=model.std.astype(np.float32),
        input_scale=first_scale,
        input_zero_point=first_zp,
        layers=layers,
        per_channel=per_channel,
        calibration=calibration,
    )
