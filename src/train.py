"""
Training script for the insurance cross‑sell model.

This script reads a CSV dataset, builds a preprocessing pipeline,
trains an XGBoost classifier and saves both the fitted model and
preprocessor to disk. Command‑line arguments allow you to specify the
input data path and output locations for the model and preprocessor.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from xgboost import XGBClassifier

from utils import read_data, build_preprocessor, save_artifacts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an insurance cross‑sell model")
    parser.add_argument(
        "--data-path",
        type=str,
        required=True,
        help="Path to the CSV dataset with features and target column",
    )
    parser.add_argument(
        "--model-out",
        type=str,
        default="models/model.pkl",
        help="Path to save the trained model",
    )
    parser.add_argument(
        "--preprocessor-out",
        type=str,
        default="models/preprocessor.pkl",
        help="Path to save the fitted preprocessor",
    )
    parser.add_argument(
        "--target-col",
        type=str,
        default="target",
        help="Name of the target column in the dataset",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    data_path = Path(args.data_path)
    model_out = Path(args.model_out)
    preprocessor_out = Path(args.preprocessor_out)

    # Read data
    df = read_data(data_path)
    if args.target_col not in df.columns:
        raise ValueError(f"Target column '{args.target_col}' not found in dataset")

    # Build preprocessor and transform features
    preprocessor = build_preprocessor(df, target_col=args.target_col)
    X = df.drop(columns=[args.target_col])
    y = df[args.target_col]

    # Fit the preprocessor on training data
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)

    # Train the model
    model = XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        use_label_encoder=False,
    )
    model.fit(X_train, y_train)

    # Evaluate on validation set
    y_pred = model.predict(X_val)
    accuracy = accuracy_score(y_val, y_pred)
    print(f"Validation accuracy: {accuracy:.4f}")
    print("Classification report:\n", classification_report(y_val, y_pred))

    # Save artifacts
    model_out.parent.mkdir(parents=True, exist_ok=True)
    save_artifacts(model, preprocessor, model_out, preprocessor_out)
    print(f"Model saved to {model_out}")
    print(f"Preprocessor saved to {preprocessor_out}")


if __name__ == "__main__":
    main()