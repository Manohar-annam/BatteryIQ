import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from preprocessing import FEATURES


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "Dataset" / "processed_data.csv"

MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. MODEL EVALUATION
# ==========================================

def evaluate_model(y_test, predictions):

    return {
        "MAE": round(
            mean_absolute_error(y_test, predictions), 4
        ),

        "RMSE": round(
            np.sqrt(
                mean_squared_error(y_test, predictions)
            ), 4
        ),

        "R2": round(
            r2_score(y_test, predictions), 4
        )
    }


# ==========================================
# 3. MODEL TRAINING
# ==========================================

def train_model(df, target, filename):

    data = df.dropna(
        subset=FEATURES + [target]
    ).copy()

    if data["cell"].nunique() < 4:

        print("Insufficient battery groups:", target)

        return {
            "status": "Insufficient training data"
        }

    X = data[FEATURES]

    y = data[target]

    groups = data["cell"]

    # Separate training and testing battery cells
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.25,
        random_state=42
    )

    train_index, test_index = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_index]
    X_test = X.iloc[test_index]

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    # ======================================
    # 4. LINEAR REGRESSION
    # ======================================

    baseline = LinearRegression()

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    # ======================================
    # 5. RANDOM FOREST REGRESSOR
    # ======================================

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # ======================================
    # 6. PERFORMANCE COMPARISON
    # ======================================

    metrics = {
        "Random Forest": evaluate_model(
            y_test, predictions
        ),

        "Linear Regression": evaluate_model(
            y_test, baseline_predictions
        ),

        "training_records": len(X_train),

        "testing_records": len(X_test),

        "training_cells": sorted(
            groups.iloc[train_index].unique().tolist()
        ),

        "testing_cells": sorted(
            groups.iloc[test_index].unique().tolist()
        )
    }

    # ======================================
    # 7. SELECT BETTER-PERFORMING MODEL
    # ======================================

    if (
        metrics["Linear Regression"]["MAE"]
        < metrics["Random Forest"]["MAE"]
    ):

        best_model = baseline

        best_model_name = "Linear Regression"

    else:

        best_model = model

        best_model_name = "Random Forest"

    # Store selected algorithm
    metrics["selected_model"] = best_model_name

    # ======================================
    # 8. SAVE TRAINED MODEL
    # ======================================

    joblib.dump(
        best_model,
        MODEL_DIR / filename
    )

    # Display training results
    print("\n" + "=" * 55)

    print("Prediction Target:", target)

    print("Selected Model:", best_model_name)

    print("=" * 55)

    print(json.dumps(metrics, indent=4))

    print("\nModel saved:", filename)

    return metrics


# ==========================================
# 9. MAIN FUNCTION
# ==========================================

def main():

    print("=" * 55)

    print("BatteryIQ - Machine Learning Training")

    print("=" * 55)

    # Check whether processed dataset exists
    if not DATA_PATH.exists():

        print("Error: Processed dataset not found.")

        print("Run backend/preprocessing.py first.")

        return

    # Load processed dataset
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")

    print("Dataset shape:", df.shape)

    print("Available battery cells:", df["cell"].nunique())

    results = {}

    # Train State of Health prediction model
    print("\nTraining Battery Health Model...")

    results["SOH"] = train_model(
        df,
        "next_soh",
        "soh_model.pkl"
    )

    # Train Remaining Useful Life prediction model
    print("\nTraining Battery Life Model...")

    results["RUL"] = train_model(
        df,
        "rul",
        "rul_model.pkl"
    )

    # Save evaluation metrics
    with open(
        MODEL_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\n" + "=" * 55)

    print("Model training completed!")

    print("SOH Model:", results["SOH"].get(
        "selected_model", "Unavailable"
    ))

    print("RUL Model:", results["RUL"].get(
        "selected_model", "Unavailable"
    ))

    print("Models saved in:", MODEL_DIR)

    print("=" * 55)


if __name__ == "__main__":
    main()