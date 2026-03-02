"""
Utility functions for data preprocessing and model loading.

This module contains helper functions for reading a CSV dataset, building
a preprocessing pipeline for mixed numerical and categorical features and
loading a trained model and preprocessor. Keeping preprocessing logic
separate from training and serving scripts promotes reuse and testability.
"""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import joblib


def read_data(path: str) -> pd.DataFrame:
    """Read a CSV file into a pandas DataFrame.

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame containing the dataset.
    """
    return pd.read_csv(path)


def build_preprocessor(df: pd.DataFrame, target_col: str = "target") -> ColumnTransformer:
    """Create a preprocessing pipeline for numeric and categorical features.

    The pipeline scales numeric features and one‑hot encodes categorical
    features. It infers feature types from the DataFrame dtypes.

    Args:
        df: DataFrame containing the training data.
        target_col: Name of the target variable to exclude from features.

    Returns:
        A fitted ColumnTransformer.
    """
    # Separate features and target
    feature_df = df.drop(columns=[target_col])
    numeric_features = feature_df.select_dtypes(include=["int", "float"]).columns
    categorical_features = feature_df.select_dtypes(exclude=["int", "float"]).columns

    # Define transformers
    numeric_transformer = StandardScaler()
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def save_artifacts(model, preprocessor, model_path: str, preprocessor_path: str) -> None:
    """Persist the model and preprocessor to disk using joblib."""
    joblib.dump(model, model_path)
    joblib.dump(preprocessor, preprocessor_path)


def load_artifacts(model_path: str, preprocessor_path: str):
    """Load the model and preprocessor from disk."""
    model = joblib.load(model_path)
    preprocessor = joblib.load(preprocessor_path)
    return model, preprocessor