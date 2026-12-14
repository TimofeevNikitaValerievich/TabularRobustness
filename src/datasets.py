from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


@dataclass
class Dataset:
    name: str
    X: pd.DataFrame
    y: pd.Series
    categorical_features: list[str]
    numerical_features: list[str]


@dataclass
class DatasetSplit:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame

    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series


def load_adult() -> Dataset:
    data = fetch_openml(
        data_id=1590,
        as_frame=True,
        data_home=DATA_DIR,
    )

    X = data.data.copy()

    target = data.target.astype("string").str.strip().str.rstrip(".")
    y = target.map({"<=50K": 0, ">50K": 1})

    if y.isna().any():
        raise ValueError("Missing or unexpected target labels")

    y = y.astype(int)

    numerical_features = X.select_dtypes(include="number").columns.tolist()

    categorical_features = [c for c in X.columns if c not in numerical_features]

    for column in categorical_features:
        X[column] = X[column].astype("string").str.strip().replace("?", pd.NA)

    return Dataset(
        name="adult",
        X=X,
        y=y,
        categorical_features=categorical_features,
        numerical_features=numerical_features,
    )


def split_dataset(
    dataset: Dataset,
    seed: int = RANDOM_SEED,
) -> DatasetSplit:
    X_train, X_temp, y_train, y_temp = train_test_split(
        dataset.X,
        dataset.y,
        test_size=0.4,
        random_state=seed,
        stratify=dataset.y,
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.5,
        random_state=seed,
        stratify=y_temp,
    )

    return DatasetSplit(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
    )


def main():
    dataset = load_adult()
    split = split_dataset(dataset)

    print(f"Dataset: {dataset.name}")
    print(f"Samples: {len(dataset.X)}")
    print(f"Features: {dataset.X.shape[1]}")

    print(f"\nNumerical: {dataset.numerical_features}")
    print(f"Categorical: {dataset.categorical_features}")

    print("\nDataset split:")

    for name, y in [
        ("Train", split.y_train),
        ("Validation", split.y_val),
        ("Test", split.y_test),
    ]:
        print(f"{name:12} | Samples: {len(y):6} | Positive class: {y.mean():.2%}")

    print("\nTraining data preview:")
    print(split.X_train.head())


if __name__ == "__main__":
    main()
