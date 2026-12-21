import numpy as np
import pytest

from tinyq import CLASSES, FEATURE_NAMES, MLP, extract_features, make_dataset, simulate_signal


def test_dataset_shapes_and_balance():
    X, y = make_dataset(20, seed=3)
    assert X.shape == (80, len(FEATURE_NAMES)) and X.dtype == np.float32
    assert np.bincount(y).tolist() == [20] * len(CLASSES)
    assert np.isfinite(X).all()


def test_dataset_is_deterministic():
    a, _ = make_dataset(5, seed=7)
    b, _ = make_dataset(5, seed=7)
    np.testing.assert_array_equal(a, b)


def test_bearing_fault_is_impulsive():
    rng = np.random.default_rng(0)
    kurt = FEATURE_NAMES.index("kurtosis")
    normal = np.mean([extract_features(simulate_signal(0, rng))[kurt] for _ in range(30)])
    fault = np.mean([extract_features(simulate_signal(3, rng))[kurt] for _ in range(30)])
    assert fault > normal


def test_float_model_learns(trained):
    model, (_, _, X_test, y_test) = trained
    assert model.accuracy(X_test, y_test) >= 0.9


def test_save_load_round_trip(trained, tmp_path):
    model, (_, _, X_test, _) = trained
    path = tmp_path / "m.npz"
    model.save(path)
    loaded = MLP.load(path)
    np.testing.assert_allclose(loaded.forward(X_test), model.forward(X_test), rtol=1e-6)


def test_rejects_degenerate_architecture():
    with pytest.raises(ValueError):
        MLP([4])
