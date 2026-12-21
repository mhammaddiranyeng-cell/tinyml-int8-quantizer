"""tinyq: post-training int8 quantisation and C export for tiny MLPs."""
from .data import CLASSES, FEATURE_NAMES, extract_features, make_dataset, simulate_signal
from .export_c import export_c
from .mlp import MLP
from .quantize import QuantizedMLP, quantize_model

__all__ = [
    "CLASSES", "FEATURE_NAMES", "MLP", "QuantizedMLP", "export_c", "extract_features",
    "make_dataset", "quantize_model", "simulate_signal",
]
__version__ = "0.1.0"
