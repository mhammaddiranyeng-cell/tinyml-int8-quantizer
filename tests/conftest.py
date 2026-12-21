import pytest

from tinyq.cli import train_model


@pytest.fixture(scope="session")
def trained():
    """(model, (X_train, y_train, X_test, y_test)) trained once per test session."""
    return train_model(seed=0, epochs=40)
