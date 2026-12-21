import numpy as np
import pytest

from tinyq.quantize import multiply_by_quantized_multiplier, quantize_multiplier


@pytest.mark.parametrize("real", [1e-6, 0.0003, 0.0123, 0.5, 0.75, 0.999999, 1.0, 3.7])
def test_quantize_multiplier_reconstructs_value(real):
    m0, shift = quantize_multiplier(real)
    assert 2**30 <= m0 < 2**31
    assert m0 * 2.0 ** (shift - 31) == pytest.approx(real, rel=1e-9)


def test_zero_and_tiny_multipliers_encode_as_zero():
    assert quantize_multiplier(0.0) == (0, 0)
    assert quantize_multiplier(1e-20) == (0, 0)


def test_requantize_matches_float_rounding_within_one():
    rng = np.random.default_rng(1)
    acc = rng.integers(-2_000_000, 2_000_000, size=5000)
    for real in (0.00042, 0.0187, 0.31, 1.9):
        m0, shift = quantize_multiplier(real)
        got = multiply_by_quantized_multiplier(acc, m0, shift)
        assert np.max(np.abs(got - np.round(acc * real))) <= 1


@pytest.mark.parametrize("acc,expected", [(5, 3), (-5, -2), (3, 2), (-3, -1), (4, 2), (-4, -2)])
def test_high_mul_tie_behaviour_matches_gemmlowp(acc, expected):
    # M = 0.5 -> m0 = 2^30, shift 0: only SaturatingRoundingDoublingHighMul runs.
    # gemmlowp/TFLite round positive ties up and negative ties toward zero here.
    m0, shift = quantize_multiplier(0.5)
    assert (m0, shift) == (2**30, 0)
    assert int(multiply_by_quantized_multiplier(acc, m0, shift)) == expected


@pytest.mark.parametrize("acc,expected", [(6, 2), (-6, -2), (10, 3), (-10, -3), (8, 2), (-8, -2)])
def test_rounding_right_shift_rounds_half_away_from_zero(acc, expected):
    # M = 0.25 -> m0 = 2^30, shift -1: high-mul halves exactly, then RoundingDivideByPOT.
    m0, shift = quantize_multiplier(0.25)
    assert shift == -1
    assert int(multiply_by_quantized_multiplier(acc, m0, shift)) == expected


def test_per_channel_vectors_broadcast():
    acc = np.array([[1000, 1000], [-1000, -1000]])
    m = [quantize_multiplier(0.1), quantize_multiplier(0.01)]
    out = multiply_by_quantized_multiplier(acc, [a for a, _ in m], [b for _, b in m])
    assert out.tolist() == [[100, 10], [-100, -10]]
