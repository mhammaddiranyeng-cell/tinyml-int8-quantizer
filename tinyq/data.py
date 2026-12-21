"""Synthetic vibration dataset for machine-condition classification.

Each sample is a 512-point accelerometer window sampled at 2 kHz, reduced to a
16-value feature vector (time-domain statistics + log band energies). This is
the kind of feature vector an ESP32 can compute on-device before running a
tiny int8 classifier.
"""
from __future__ import annotations

import numpy as np

CLASSES = ("normal", "imbalance", "misalignment", "bearing_fault")
FS = 2000  # Hz
N_SAMPLES = 512
BANDS_HZ = (
    (0, 35), (35, 70), (70, 105), (105, 200), (200, 300),
    (300, 450), (450, 550), (550, 700), (700, 850), (850, 1001),
)
FEATURE_NAMES = (
    "rms", "peak", "crest", "kurtosis", "skewness", "mean_abs",
    *(f"band_{lo}_{hi}" for lo, hi in BANDS_HZ),
)
N_FEATURES = len(FEATURE_NAMES)


def simulate_signal(cls: int, rng: np.random.Generator) -> np.ndarray:
    """Return one raw vibration window for class index ``cls``."""
    t = np.arange(N_SAMPLES) / FS
    shaft_hz = rng.uniform(20.0, 30.0)
    one_x = rng.uniform(0.2, 0.5)
    if cls == 1:  # imbalance: strong 1x (shaft-speed) component
        one_x += rng.uniform(0.35, 1.0)
    x = one_x * np.sin(2 * np.pi * shaft_hz * t + rng.uniform(0, 2 * np.pi))
    x += rng.normal(0.0, rng.uniform(0.05, 0.2), N_SAMPLES)

    if cls == 2:  # misalignment: strong 2x and some 3x
        x += rng.uniform(0.25, 0.6) * np.sin(2 * np.pi * 2 * shaft_hz * t + rng.uniform(0, 2 * np.pi))
        x += rng.uniform(0.05, 0.25) * np.sin(2 * np.pi * 3 * shaft_hz * t + rng.uniform(0, 2 * np.pi))
    elif cls == 3:  # outer-race bearing fault: periodic impacts ringing a resonance
        bpfo = rng.uniform(80.0, 120.0)
        resonance = rng.uniform(550.0, 800.0)
        amp = rng.uniform(0.3, 0.9)
        tau = np.arange(0, 0.01, 1 / FS)
        ring = amp * np.exp(-tau * 600) * np.sin(2 * np.pi * resonance * tau)
        for start in np.arange(rng.uniform(0, 1 / bpfo), t[-1], 1 / bpfo):
            i = int(start * FS)
            seg = ring[: N_SAMPLES - i]
            x[i : i + len(seg)] += seg
    return x


def extract_features(x: np.ndarray) -> np.ndarray:
    """Compute the 16 features listed in ``FEATURE_NAMES``."""
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean()
    std = centered.std() + 1e-12
    rms = np.sqrt(np.mean(x**2))
    peak = np.max(np.abs(x))
    feats = [
        rms,
        peak,
        peak / (rms + 1e-12),
        np.mean(centered**4) / std**4,
        np.mean(centered**3) / std**3,
        np.mean(np.abs(x)),
    ]
    spectrum = np.abs(np.fft.rfft(centered * np.hanning(len(x)))) ** 2
    freqs = np.fft.rfftfreq(len(x), 1 / FS)
    for lo, hi in BANDS_HZ:
        band = spectrum[(freqs >= lo) & (freqs < hi)].sum()
        feats.append(np.log10(band + 1e-6))
    return np.asarray(feats, dtype=np.float32)


def make_dataset(n_per_class: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Generate a shuffled, balanced dataset: X (n, 16) float32, y (n,) int64."""
    rng = np.random.default_rng(seed)
    X, y = [], []
    for cls in range(len(CLASSES)):
        for _ in range(n_per_class):
            X.append(extract_features(simulate_signal(cls, rng)))
            y.append(cls)
    X = np.stack(X).astype(np.float32)
    y = np.asarray(y, dtype=np.int64)
    order = rng.permutation(len(y))
    return X[order], y[order]
