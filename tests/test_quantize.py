import numpy as np
import pytest

from tinyq.quantize import (
    asymmetric_params,
    dequantize,
    quantize,
    quantize_model,
    quantize_weights,
)


@pytest.mark.parametrize("rmin,rmax", [(-1.0, 1.0), (0.0, 6.0), (-0.3, 4.2), (0.5, 2.0), (-3.0, -1.0)])
def test_zero_is_exactly_representable(rmin, rmax):
    scale, zp = asymmetric_params(rmin, rmax)
    assert -128 <= zp <= 127
    assert dequantize(quantize(np.array([0.0]), scale, zp), scale, zp)[0] == 0.0


def test_round_trip_error_is_at_most_half_a_step():
    x = np.linspace(-2.5, 7.5, 1001)
    scale, zp = asymmetric_params(x.min(), x.max())
    err = np.abs(dequantize(quantize(x, scale, zp), scale, zp) - x)
    assert err.max() <= scale / 2 + 1e-6


def test_out_of_range_values_saturate():
    scale, zp = asymmetric_params(-1.0, 1.0)
    q = quantize(np.array([-100.0, 100.0]), scale, zp)
    assert q.tolist() == [-128, 127]


def test_weights_are_symmetric_int8():
    rng = np.random.default_rng(0)
    q, scales = quantize_weights(rng.normal(size=(8, 5)))
    assert q.dtype == np.int8 and q.min() >= -127 and q.max() <= 127
    assert scales.shape == (8,)


def test_per_channel_beats_per_tensor_on_unbalanced_rows():
    rng = np.random.default_rng(0)
    W = rng.normal(size=(6, 20)) * np.array([10.0, 0.05, 1.0, 0.01, 3.0, 0.2])[:, None]

    def rel_err(per_channel):
        q, s = quantize_weights(W, per_channel)
        recon = q * s[:, None]
        return np.mean(np.abs(recon - W) / (np.abs(W).max(axis=1, keepdims=True)))

    assert rel_err(True) < rel_err(False) / 5


def test_all_zero_row_does_not_divide_by_zero():
    q, s = quantize_weights(np.zeros((2, 3)))
    assert np.all(q == 0) and np.all(s == 1.0)


@pytest.mark.parametrize("per_channel", [True, False])
@pytest.mark.parametrize("calibration", ["minmax", "percentile"])
def test_int8_model_tracks_float_model(trained, per_channel, calibration):
    model, (X_train, _, X_test, y_test) = trained
    q = quantize_model(model, X_train[:200], per_channel=per_channel, calibration=calibration)
    float_pred = model.predict(X_test)
    assert q.accuracy(X_test, y_test) >= model.accuracy(X_test, y_test) - 0.03
    assert np.mean(q.predict(X_test) == float_pred) >= 0.95
    assert q.nbytes < 0.4 * 4 * (model.n_params + 2 * model.sizes[0])


def test_integer_inference_output_is_int8(trained):
    model, (X_train, _, X_test, _) = trained
    q = quantize_model(model, X_train[:100])
    out = q.infer_int8(q.quantize_input(X_test[:10]))
    assert out.dtype == np.int8 and out.shape == (10, model.sizes[-1])


def test_unknown_calibration_method_rejected(trained):
    model, (X_train, *_) = trained
    with pytest.raises(ValueError):
        quantize_model(model, X_train[:10], calibration="magic")
