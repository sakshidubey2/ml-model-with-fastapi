from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.ml.data import CAT_FEATURES, process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    load_artifact,
    performance_on_categorical_slice,
    save_artifact,
    train_model,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "census.csv"


@pytest.fixture(scope="module")
def data():
    """A reproducible sample of the cleaned census data."""
    df = pd.read_csv(DATA_PATH)
    return df.sample(n=1000, random_state=0)


@pytest.fixture(scope="module")
def processed(data):
    X, y, encoder, lb = process_data(
        data, categorical_features=CAT_FEATURES, label="salary",
        training=True
    )
    return X, y, encoder, lb


def test_process_data(data, processed):
    """process_data returns arrays of matching length and fitted
    preprocessing objects."""
    X, y, encoder, lb = processed
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert isinstance(encoder, OneHotEncoder)
    assert isinstance(lb, LabelBinarizer)
    assert X.shape[0] == y.shape[0] == len(data)
    assert set(np.unique(y)) <= {0, 1}


def test_train_model(processed):
    """train_model returns a fitted RandomForestClassifier."""
    X, y, _, _ = processed
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")


def test_inference(processed):
    """inference returns one binary prediction per input row."""
    X, y, _, _ = processed
    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == (X.shape[0],)
    assert set(np.unique(preds)) <= {0, 1}


def test_compute_model_metrics():
    """compute_model_metrics returns the expected precision, recall and F1
    for a known example."""
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 0, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert isinstance(precision, float)
    assert precision == pytest.approx(0.5)
    assert recall == pytest.approx(0.5)
    assert fbeta == pytest.approx(0.5)


def test_save_and_load_artifact(tmp_path, processed):
    """An artifact saved to disk is loaded back with the same type."""
    _, _, encoder, _ = processed
    path = tmp_path / "encoder.pkl"
    save_artifact(encoder, path)
    loaded = load_artifact(path)
    assert isinstance(loaded, OneHotEncoder)
    assert loaded.categories_[0].tolist() == encoder.categories_[0].tolist()


def test_performance_on_categorical_slice(data, processed):
    """Slice metrics are floats between 0 and 1."""
    X, y, encoder, lb = processed
    model = train_model(X, y)
    metrics = performance_on_categorical_slice(
        data, "education", "Bachelors", CAT_FEATURES, "salary",
        encoder, lb, model
    )
    assert len(metrics) == 3
    for m in metrics:
        assert isinstance(m, float)
        assert 0.0 <= m <= 1.0


def test_saved_artifacts_load():
    """The committed model artifacts load and are of the expected types."""
    model_dir = Path(__file__).resolve().parents[1] / "model"
    assert isinstance(load_artifact(model_dir / "model.pkl"),
                      RandomForestClassifier)
    assert isinstance(load_artifact(model_dir / "encoder.pkl"),
                      OneHotEncoder)
    assert isinstance(load_artifact(model_dir / "lb.pkl"), LabelBinarizer)
