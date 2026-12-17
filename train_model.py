"""Train and evaluate the Telco MonthlyCharges regression pipeline."""
from __future__ import annotations

import argparse
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "MonthlyCharges"
NUMERIC_FEATURES = ["tenure"]
BINARY_FEATURES = [
    "PhoneService",
    "StreamingTV",
    "InternetService",
    "PaperlessBilling",
]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES
RANDOM_STATE = 42
TEST_SIZE = 0.20


def build_pipeline() -> Pipeline:
    """Build preprocessing + regression as one serializable pipeline."""
    preprocessing = ColumnTransformer(
        transformers=[
            ("scale_numeric", StandardScaler(), NUMERIC_FEATURES),
            ("binary_features", "passthrough", BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regressor", LinearRegression()),
        ]
    )


def validate_dataset(data: pd.DataFrame) -> None:
    required_columns = FEATURES + [TARGET]
    missing_columns = [column for column in required_columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing_columns}")

    selected = data[required_columns].copy()
    missing_counts = selected.isna().sum()
    if missing_counts.any():
        problems = missing_counts[missing_counts > 0].to_dict()
        raise ValueError(f"Terdapat missing value pada kolom yang digunakan: {problems}")

    for column in required_columns:
        if not pd.api.types.is_numeric_dtype(selected[column]):
            raise TypeError(f"Kolom {column!r} harus bertipe numerik.")

    for column in BINARY_FEATURES:
        observed = set(pd.Series(selected[column].unique()).tolist())
        if not observed.issubset({0, 1}):
            raise ValueError(
                f"Kolom {column!r} harus hanya berisi kode 0 dan 1; ditemukan {sorted(observed)}"
            )

    if not selected[TARGET].nunique() > 1:
        raise ValueError("Target MonthlyCharges tidak memiliki variasi yang cukup untuk regresi.")


def train_model(data_path: Path, output_dir: Path) -> dict:
    data = pd.read_csv(data_path)
    validate_dataset(data)

    # The ready-to-model file has already been encoded and cleaned in TP5.
    # Keep only the five agreed predictors and the continuous target.
    X = data[FEATURES].copy()
    y = data[TARGET].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "R2": float(r2_score(y_test, predictions)),
    }

    # A simple mean predictor is included as a baseline, not as the final model.
    baseline_prediction = np.full(shape=len(y_test), fill_value=float(y_train.mean()))
    baseline_metrics = {
        "MAE": float(mean_absolute_error(y_test, baseline_prediction)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test, baseline_prediction))),
        "R2": float(r2_score(y_test, baseline_prediction)),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "monthly_charges_pipeline.joblib"
    metadata_path = output_dir / "model_metadata.json"
    predictions_path = output_dir / "test_predictions.csv"

    joblib.dump(model, model_path)

    prediction_frame = pd.DataFrame(
        {
            "actual_MonthlyCharges": y_test.to_numpy(),
            "predicted_MonthlyCharges": predictions,
            "absolute_error": np.abs(y_test.to_numpy() - predictions),
        }
    )
    prediction_frame.to_csv(predictions_path, index=False)

    metadata = {
        "project_name": "Telco Monthly Charges Predictor",
        "algorithm": "Linear Regression",
        "dataset": data_path.name,
        "target": TARGET,
        "features": FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "binary_features": BINARY_FEATURES,
        "encoding": {
            "0": "Tidak / No",
            "1": "Ya / Yes",
            "note": "Pemetaan biner diverifikasi dari dataset sumber dqlab_telco_final.csv.",
        },
        "split": {
            "method": "train_test_split",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "metrics": metrics,
        "baseline_mean_predictor_metrics": baseline_metrics,
        "versions": {
            "python": platform.python_version(),
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit_learn": sklearn.__version__,
            "joblib": joblib.__version__,
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_file": model_path.name,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("=== HASIL TRAINING MODEL ===")
    print(f"Dataset       : {data_path.name}")
    print(f"Jumlah data   : {len(data):,}")
    print(f"Fitur         : {', '.join(FEATURES)}")
    print(f"Target        : {TARGET}")
    print(f"Data latih    : {len(X_train):,}")
    print(f"Data uji      : {len(X_test):,}")
    print("\nMetrik model pada data uji:")
    for name, value in metrics.items():
        print(f"{name:>5}: {value:.4f}")
    print("\nMetrik baseline rata-rata pada data uji:")
    for name, value in baseline_metrics.items():
        print(f"{name:>5}: {value:.4f}")
    print("\nFile tersimpan:")
    print(f"- {model_path}")
    print(f"- {metadata_path}")
    print(f"- {predictions_path}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Telco MonthlyCharges regression model.")
    parser.add_argument(
        "--data",
        default="dqlab_telco_regresi_ready.csv",
        help="Path ke dataset siap-regresi dari TP5.",
    )
    parser.add_argument(
        "--output-dir",
        default="models",
        help="Folder output model dan metadata.",
    )
    args = parser.parse_args()
    train_model(Path(args.data), Path(args.output_dir))


if __name__ == "__main__":
    main()
