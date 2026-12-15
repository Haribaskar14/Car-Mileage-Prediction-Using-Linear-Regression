"""Backend data loading and Linear Regression pipeline for Car Mileage Prediction."""

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

DATASET_PATH = "auto-mpg.csv"

FEATURE_COLUMNS = [
    "cylinders",
    "displacement",
    "horsepower",
    "weight",
    "acceleration",
    "model year",
    "origin",
]

TARGET_COLUMN = "mpg"


@dataclass
class DatasetInfo:
    """Metadata captured during dataset loading and cleaning."""

    raw_rows: int
    raw_cols: int
    cleaned_rows: int
    cleaned_cols: int
    dropped_rows: int
    feature_count: int


@dataclass
class TrainedModelResult:
    """Container for the trained Linear Regression model and evaluation outputs."""

    model: LinearRegression
    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    y_pred: Any
    train_r2: float
    test_r2: float
    mae: float


def load_and_prepare_data(
    dataset_path: str = DATASET_PATH,
) -> tuple[pd.DataFrame, DatasetInfo]:
    """Load auto-mpg.csv via relative path, coerce horsepower, and drop missing values."""
    raw_df = pd.read_csv(dataset_path)
    raw_rows, raw_cols = raw_df.shape

    df = raw_df.copy()
    df["horsepower"] = pd.to_numeric(df["horsepower"], errors="coerce")
    df = df.dropna()

    cleaned_rows, cleaned_cols = df.shape
    info = DatasetInfo(
        raw_rows=raw_rows,
        raw_cols=raw_cols,
        cleaned_rows=cleaned_rows,
        cleaned_cols=cleaned_cols,
        dropped_rows=raw_rows - cleaned_rows,
        feature_count=len(FEATURE_COLUMNS),
    )
    return df, info


def train_mpg_model(df: pd.DataFrame) -> TrainedModelResult:
    """Train the Linear Regression model using an 80/20 split (random_state=42)."""
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return TrainedModelResult(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        y_pred=y_pred,
        train_r2=float(model.score(X_train, y_train)),
        test_r2=float(r2_score(y_test, y_pred)),
        mae=float(mean_absolute_error(y_test, y_pred)),
    )


def predict_mpg(model: LinearRegression, features: dict[str, float]) -> float:
    """Predict fuel efficiency (MPG) from the seven vehicle specification inputs."""
    input_df = pd.DataFrame(
        [[features[col] for col in FEATURE_COLUMNS]],
        columns=FEATURE_COLUMNS,
    )
    prediction = model.predict(input_df)
    return float(prediction[0])
