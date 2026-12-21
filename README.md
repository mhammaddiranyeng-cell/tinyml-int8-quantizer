# tinyml-int8-quantizer

[![CI](https://github.com/mhammaddiranyeng-cell/tinyml-int8-quantizer/actions/workflows/ci.yml/badge.svg)](https://github.com/mhammaddiranyeng-cell/tinyml-int8-quantizer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![License](https://img.shields.io/badge/license-MIT-green)

Post-training **int8 quantisation** for tiny neural networks, with **integer-only inference** and
**dependency-free C export** for ESP32, STM32 or Arduino boards. The int8 model shrinks
the flash footprint to about a third of float32 and makes the **same top-1 prediction as the float model on 100% of the test set**.
The exported C is tested to give **exactly the same outputs** as the Python reference.

It covers the gap between "my model works in a notebook" and "it runs on a €4 microcontroller next to the
motor", without TensorFlow, PyTorch or any hardware. NumPy is the only dependency.

## The problem

Edge AI on a factory floor (vibration monitoring, waste sorting, pump protection) usually runs on boards
with no FPU budget to spare, a few hundred KB of flash and no room for a full runtime. Quantising to int8
helps, but the details are easy to get wrong: zero-points, bias scales, per-channel scales, fixed-point
requantisation and rounding. When they are wrong the model either loses accuracy or gives different
results on the device than on the PC. This project implements the whole TFLite/CMSIS-NN-style int8
scheme in about 200 lines of readable Python and checks every step.

## How it works

```mermaid
flowchart LR
    A[Vibration window<br/>512 samples @ 2 kHz] --> B[16 features<br/>RMS, crest, kurtosis,<br/>log band energies]
    B --> C[Float32 MLP<br/>16-32-16-4, NumPy + Adam]
    C --> D[Calibration<br/>min/max or percentile]
    D --> E[Quantise<br/>int8 weights per-channel<br/>int32 bias, Q31 multipliers]
    E --> F[Integer-only inference<br/>Python reference]
    E --> G[C99 export<br/>tinyq_model.c / .h]
    F <-->|bit-exact test| G
    G --> H[ESP32 / STM32 / Arduino]
```

| Stage | Details |
|---|---|
| Dataset | Simulated accelerometer signals for **normal / imbalance / misalignment / bearing fault** (1x, 2x/3x harmonics, BPFO impacts ringing a structural resonance), turned into 16 features |
| Float model | NumPy MLP with He init, Adam, weight decay; input standardisation is stored in the model |
| Activations | Asymmetric int8 `real = s·(q − zp)`; zero is always exactly representable; ReLU fused as a clamp at `zp` |
| Weights | Symmetric int8 in `[-127, 127]`, **per-tensor or per-channel** scales |
| Bias | int32 with scale `s_in · s_w` |
| Requantisation | `M = s_in·s_w / s_out` encoded as Q31 `m0` + `shift`; gemmlowp `SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT` |
| Calibration | `minmax` or `percentile` (outlier clipping) |
| Export | One `.c` + `.h` with `const` arrays in flash, two ping-pong int8 buffers in RAM, no malloc, no libraries |

## Example output

`python -m tinyq demo` trains, quantises, compares and exports:

| Configuration | Test accuracy | Top-1 agreement vs float | Logit MAE | Flash (bytes) | Size vs float | RAM arena (bytes) |
|---|---:|---:|---:|---:|---:|---:|
| float32 reference | 95.75% | 100.00% | 0.0000 | 4688 | 100% | 256 |
| int8 per-tensor, min/max | 95.75% | 100.00% | 0.2328 | 1684 | 36% | 64 |
| int8 per-channel, min/max | 95.75% | 100.00% | 0.2316 | 1684 | 36% | 64 |
| int8 per-channel, p99.9 | 95.75% | 100.00% | 0.3395 | 1684 | 36% | 64 |

Confusion matrix (int8 per-channel, min/max):

| true \ pred | normal | imbalance | misalignment | bearing_fault |
|---|---:|---:|---:|---:|
| normal | 92 | 0 | 0 | 8 |
| imbalance | 0 | 100 | 0 | 0 |
| misalignment | 0 | 0 | 100 | 0 |
| bearing_fault | 9 | 0 | 0 | 91 |

The model is tiny (1,140 parameters), so per-channel scales only slightly lower the logit error here. On weight
matrices with unbalanced rows the difference is large, and `tests/test_quantize.py` checks that per-channel gives at least 5x less error there.
Flash size includes per-channel multipliers in both modes, so the two int8 rows are the same size.

## Quick start

```bash
git clone https://github.com/mhammaddiranyeng-cell/tinyml-int8-quantizer.git
cd tinyml-int8-quantizer
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m tinyq demo --out out          # train + report + C export -> out/
pytest -q                               # 50 tests, including C bit-exactness
```

Step by step:

```bash
python -m tinyq train  --model model.npz
python -m tinyq report --model model.npz
python -m tinyq export --model model.npz --out c_model            # per-channel, min/max
python -m tinyq export --model model.npz --out c_model --per-tensor --calibration percentile
```

As a library:

```python
from tinyq import MLP, make_dataset, quantize_model, export_c, CLASSES

X, y = make_dataset(300)
model = MLP([16, 32, 16, 4]); model.fit(X, y)
q = quantize_model(model, X[:200], per_channel=True, calibration="minmax")
print(q.accuracy(X, y), q.nbytes, "bytes")
export_c(q, "c_model", CLASSES)
```

## Running on a microcontroller

The exported API:

```c
void tinyq_infer_int8(const int8_t *input, int8_t *output); // integer-only core
int  tinyq_predict(const float *features);                  // normalise + quantise + argmax
extern const char *const tinyq_class_names[TINYQ_N_OUTPUTS];
```

See [`examples/esp32_vibration_monitor.ino`](examples/esp32_vibration_monitor.ino) for an Arduino-core ESP32 sketch.
It needs about 1.7 KB of flash and 64 bytes of activation RAM.

## How correctness is tested

- **Fixed-point maths:** multiplier encoding round-trips, requantisation stays within ±1 LSB of float rounding, and tie-rounding matches gemmlowp.
- **Quantisation:** zero is exactly representable, round-trip error is at most half a step, values saturate, and per-channel beats per-tensor.
- **Model level:** for every calibration and scale mode, int8 accuracy is within 3 points of float, top-1 agreement is at least 95%, and size is under 40% of float.
- **C export:** the generated code is compiled with `cc -std=c99 -Wall -Werror` and run on the whole test set, and its int8 logits must equal the Python reference **exactly**. This runs in CI on Ubuntu.

## Tech

Python 3.12 · NumPy · pytest · C99 · GitHub Actions. The quantisation scheme follows TFLite / CMSIS-NN
(asymmetric activations, symmetric per-channel weights, gemmlowp fixed-point requantisation).

## Related work

Part of a series on edge AI and industrial automation, together with
[edge-yolo-benchmark](https://github.com/mhammaddiranyeng-cell/edge-yolo-benchmark),
[vibration-fault-diagnosis](https://github.com/mhammaddiranyeng-cell/vibration-fault-diagnosis) and
[RiverExtract](https://github.com/mhammaddiranyeng-cell/RiverExtract).

## License

MIT
