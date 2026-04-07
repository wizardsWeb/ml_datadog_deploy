"""
Train a RandomForestClassifier on the Iris dataset and persist it with joblib.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Fixed seed so monitor.py can rebuild the same train/test split.
RANDOM_STATE = 42
MODEL_PATH = Path(__file__).resolve().parent / "model.pkl"


def load_iris_dataframe() -> tuple[pd.DataFrame, pd.Series]:
    """Load Iris as a pandas DataFrame and target series."""
    bunch = load_iris(as_frame=True)
    X = bunch.data
    y = bunch.target
    return X, y


def train_random_forest(
    X: pd.DataFrame, y: pd.Series, random_state: int = RANDOM_STATE
) -> tuple[RandomForestClassifier, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Split data, fit RandomForestClassifier, and return model and test sets.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=random_state,
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test


def save_model(model: RandomForestClassifier, path: Path = MODEL_PATH) -> Path:
    """Serialize the trained model to disk."""
    joblib.dump(model, path)
    return path


def main() -> None:
    X, y = load_iris_dataframe()
    model, X_test, y_test = train_random_forest(X, y)
    out = save_model(model)
    print(f"Trained RandomForestClassifier on Iris ({len(X)} samples).")
    print(f"Hold-out test set size: {len(X_test)} samples.")
    print(f"Model saved to: {out}")


if __name__ == "__main__":
    main()
