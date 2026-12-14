from types import SimpleNamespace

import pandas as pd
import pytest

from src.datasets import Dataset, load_adult, split_dataset


@pytest.fixture
def dataset():
    return Dataset(
        name="synthetic",
        X=pd.DataFrame(
            {
                "age": range(100),
                "category": ["A", "B"] * 50,
            }
        ),
        y=pd.Series([0, 0, 0, 1, 1] * 20),
        categorical_features=["category"],
        numerical_features=["age"],
    )


def test_split_sizes(dataset):
    split = split_dataset(dataset)

    assert len(split.X_train) == 60
    assert len(split.X_val) == 20
    assert len(split.X_test) == 20


def test_no_overlap(dataset):
    split = split_dataset(dataset)

    train = set(split.X_train.index)
    val = set(split.X_val.index)
    test = set(split.X_test.index)

    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)

    assert train | val | test == set(dataset.X.index)


def test_stratification(dataset):
    split = split_dataset(dataset)

    for y in (split.y_train, split.y_val, split.y_test):
        assert y.mean() == pytest.approx(dataset.y.mean())


def test_reproducibility(dataset):
    first = split_dataset(dataset, seed=42)
    second = split_dataset(dataset, seed=42)

    for name in ("X_train", "X_val", "X_test"):
        pd.testing.assert_frame_equal(
            getattr(first, name),
            getattr(second, name),
        )


def test_alignment(dataset):
    split = split_dataset(dataset)

    for X, y in [
        (split.X_train, split.y_train),
        (split.X_val, split.y_val),
        (split.X_test, split.y_test),
    ]:
        pd.testing.assert_series_equal(
            y,
            dataset.y.loc[X.index],
        )


def test_load_adult(monkeypatch):
    raw = SimpleNamespace(
        data=pd.DataFrame(
            {
                "age": [20, 40],
                "workclass": ["?", "Private"],
            }
        ),
        target=pd.Series(["<=50K", ">50K."]),
    )

    monkeypatch.setattr(
        "src.datasets.fetch_openml",
        lambda **kwargs: raw,
    )

    dataset = load_adult()

    assert dataset.y.tolist() == [0, 1]
    assert dataset.numerical_features == ["age"]
    assert dataset.categorical_features == ["workclass"]
    assert pd.isna(dataset.X.loc[0, "workclass"])
