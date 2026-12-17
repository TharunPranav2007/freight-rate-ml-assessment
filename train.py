
"""
Freight Rate Prediction Assessment
----------------------------------
1. Load development data.
2. Engineer features.
3. Perform chronological validation.
4. Evaluate full and December-compatible models.
5. Train final models on all development records.
6. Save models and evaluation results.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from catboost import CatBoostRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_FILE = DATA_DIR / "train-test.csv"

TARGET = "posted_rate"

RANDOM_SEED = 42

MAX_ITERATIONS = 2000
EARLY_STOPPING_ROUNDS = 150

# Chronological validation periods.
FOLDS = [
    ("2025-07-01", "2025-08-01"),
    ("2025-08-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01"),
]


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

FULL_FEATURES = [
    "pickup",
    "delivery",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "distance",
    "equipment",
    "weight",
    "market_index",
    "quote_signal",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "route",
]

DECEMBER_FEATURES = [
    "pickup",
    "delivery",
    "distance",
    "equipment",
    "weight",
    "year",
    "month",
    "day",
    "day_of_week",
    "day_of_year",
    "is_weekend",
    "route",
]

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
    "route",
]


# ============================================================
# 3. DATA LOADING
# ============================================================

def load_training_data():

    if not TRAIN_FILE.exists():
        raise FileNotFoundError(
            f"Training dataset not found: {TRAIN_FILE}"
        )

    df = pd.read_csv(TRAIN_FILE)

    required_columns = (
        FULL_FEATURES
        + ["load_id", "date", TARGET]
    )

    # Check original input columns.
    required_original = [
        "load_id",
        "pickup",
        "delivery",
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "equipment",
        "weight",
        "date",
        "market_index",
        "quote_signal",
        TARGET,
    ]

    missing = set(required_original) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing training columns: {sorted(missing)}"
        )

    if df.empty:
        raise ValueError("Training dataset is empty.")

    if df["load_id"].isna().any():
        raise ValueError("Missing training load IDs.")

    if df["load_id"].duplicated().any():
        raise ValueError("Duplicate training load IDs.")

    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    )

    if df["date"].isna().any():
        raise ValueError("Invalid training dates.")

    df[TARGET] = pd.to_numeric(
        df[TARGET],
        errors="coerce"
    )

    if (
        df[TARGET].isna().any()
        or not np.isfinite(df[TARGET]).all()
    ):
        raise ValueError("Invalid target values.")

    if (df[TARGET] <= 0).any():
        raise ValueError(
            "Training target contains non-positive values."
        )

    df = df.sort_values("date").reset_index(drop=True)

    print("\nTRAINING DATA LOADED")
    print("--------------------")
    print("Rows:", len(df))
    print("Columns:", len(df.columns))
    print("Date range:", df["date"].min(), "to", df["date"].max())

    return df


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def preprocess_data(df):

    data = df.copy()

    # Convert date into datetime.
    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    if data["date"].isna().any():
        raise ValueError("Invalid dates during preprocessing.")

    # Handle invalid weights.
    data["weight"] = pd.to_numeric(
        data["weight"],
        errors="coerce"
    )

    data.loc[
        data["weight"] <= 0,
        "weight"
    ] = np.nan

    # Handle invalid numerical values.
    numeric_columns = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight",
        "market_index",
        "quote_signal",
    ]

    for col in numeric_columns:

        if col in data.columns:

            data[col] = pd.to_numeric(
                data[col],
                errors="coerce"
            )

            data[col] = data[col].replace(
                [np.inf, -np.inf],
                np.nan
            )

    # Date-based features.
    data["year"] = data["date"].dt.year
    data["month"] = data["date"].dt.month
    data["day"] = data["date"].dt.day

    data["day_of_week"] = (
        data["date"].dt.dayofweek
    )

    data["day_of_year"] = (
        data["date"].dt.dayofyear
    )

    data["is_weekend"] = (
        data["date"].dt.dayofweek >= 5
    ).astype(int)

    # Route feature.
    pickup = data["pickup"].fillna("Unknown").astype(str)
    delivery = data["delivery"].fillna("Unknown").astype(str)

    data["route"] = pickup + "_" + delivery

    # Categorical preprocessing.
    for col in CATEGORICAL_FEATURES:

        data[col] = (
            data[col]
            .fillna("Unknown")
            .astype(str)
        )

    return data


# ============================================================
# 5. CREATE CATBOOST MODEL
# ============================================================

def create_model(iterations=MAX_ITERATIONS):

    return CatBoostRegressor(
        iterations=iterations,
        depth=8,
        learning_rate=0.04,
        loss_function="RMSE",
        eval_metric="MAE",
        random_seed=RANDOM_SEED,
        l2_leaf_reg=5,
        random_strength=1,
        verbose=False,
        allow_writing_files=False,
        thread_count=-1
    )


# ============================================================
# 6. CHRONOLOGICAL VALIDATION
# ============================================================

def evaluate_model(
    df,
    processed,
    features,
    model_name
):

    print("\n" + "=" * 65)
    print(f"CHRONOLOGICAL VALIDATION: {model_name}")
    print("=" * 65)

    results = []
    best_iterations = []

    y = df[TARGET]

    for fold_number, (start, end) in enumerate(
        FOLDS,
        start=1
    ):

        start_date = pd.Timestamp(start)
        end_date = pd.Timestamp(end)

        train_mask = (
            df["date"] < start_date
        )

        valid_mask = (
            (df["date"] >= start_date)
            & (df["date"] < end_date)
        )

        X_train = processed.loc[
            train_mask, features
        ]

        X_valid = processed.loc[
            valid_mask, features
        ]

        y_train = y.loc[train_mask]
        y_valid = y.loc[valid_mask]

        if len(X_train) == 0 or len(X_valid) == 0:
            raise ValueError(
                f"Empty data in fold {fold_number}."
            )

        print(f"\nFold {fold_number}")
        print("-" * 40)

        print("Training rows:", len(X_train))
        print("Validation rows:", len(X_valid))

        model = create_model()

        categorical = [
            col for col in CATEGORICAL_FEATURES
            if col in features
        ]

        model.fit(
            X_train,
            y_train,
            cat_features=categorical,
            eval_set=(X_valid, y_valid),
            early_stopping_rounds=EARLY_STOPPING_ROUNDS,
            verbose=False
        )

        predictions = model.predict(X_valid)

        if not np.isfinite(predictions).all():
            raise ValueError(
                "Non-finite predictions during validation."
            )

        mae = mean_absolute_error(
            y_valid,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_valid,
                predictions
            )
        )

        r2 = r2_score(
            y_valid,
            predictions
        )

        best_iteration = model.get_best_iteration()

        if best_iteration is None or best_iteration < 0:
            best_iteration = MAX_ITERATIONS - 1

        best_iterations.append(
            best_iteration + 1
        )

        results.append({
            "Model": model_name,
            "Fold": fold_number,
            "Training_Start": str(df.loc[train_mask, "date"].min().date()),
            "Training_End": str(df.loc[train_mask, "date"].max().date()),
            "Validation_Start": start,
            "Validation_End": (
                end
            ),
            "Training_Rows": len(X_train),
            "Validation_Rows": len(X_valid),
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Best_Iterations": best_iteration + 1
        })

        print("MAE :", round(mae, 2))
        print("RMSE:", round(rmse, 2))
        print("R2  :", round(r2, 4))
        print("Best iterations:", best_iteration + 1)

    results_df = pd.DataFrame(results)

    print("\nVALIDATION SUMMARY")
    print(results_df[
        ["Fold", "MAE", "RMSE", "R2"]
    ].to_string(index=False))

    summary = (
        results_df[
            ["MAE", "RMSE", "R2"]
        ].mean()
    )

    print("\nAVERAGE PERFORMANCE")
    print("MAE :", round(summary["MAE"], 2))
    print("RMSE:", round(summary["RMSE"], 2))
    print("R2  :", round(summary["R2"], 4))

    return results_df, best_iterations


# ============================================================
# 7. FINAL MODEL TRAINING
# ============================================================

def train_final_model(
    processed,
    target,
    features,
    best_iterations,
    model_name,
    output_filename
):

    iterations = max(
        300,
        int(np.median(best_iterations))
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL TRAINING:", model_name)
    print("=" * 65)

    print("Final iterations:", iterations)

    model = create_model(iterations)

    categorical = [
        col for col in CATEGORICAL_FEATURES
        if col in features
    ]

    model.fit(
        processed[features],
        target,
        cat_features=categorical,
        verbose=False
    )

    model_path = MODEL_DIR / output_filename

    model.save_model(str(model_path))

    print("Model saved:", model_path)

    # Save feature importance.
    importance = pd.DataFrame({
        "Feature": features,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance_path = (
        OUTPUT_DIR /
        f"{model_name.lower()}_feature_importance.csv"
    )

    importance.to_csv(
        importance_path,
        index=False
    )

    # Generate feature importance chart.
    plt.figure(figsize=(10, 7))

    plot_data = importance.sort_values(
        "Importance",
        ascending=True
    )

    plt.barh(
        plot_data["Feature"],
        plot_data["Importance"]
    )

    plt.title(f"{model_name} - Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()

    chart_path = (
        OUTPUT_DIR /
        f"{model_name.lower()}_feature_importance.png"
    )

    plt.savefig(
        chart_path,
        dpi=180
    )

    plt.close()

    return model


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\nFREIGHT RATE PREDICTION")
    print("======================")

    # Load original data.
    train = load_training_data()

    # Preprocess.
    processed = preprocess_data(train)

    y = train[TARGET]

    # --------------------------------------------------------
    # FULL FEATURE MODEL VALIDATION
    # --------------------------------------------------------

    full_results, full_iterations = evaluate_model(
        train,
        processed,
        FULL_FEATURES,
        "Full_Feature_CatBoost"
    )

    # --------------------------------------------------------
    # DECEMBER COMPATIBLE MODEL VALIDATION
    # --------------------------------------------------------

    december_results, december_iterations = evaluate_model(
        train,
        processed,
        DECEMBER_FEATURES,
        "December_CatBoost"
    )

    # Combine validation results.
    all_results = pd.concat(
        [full_results, december_results],
        ignore_index=True
    )

    results_path = OUTPUT_DIR / "validation_metrics.csv"

    all_results.to_csv(
        results_path,
        index=False
    )

    print("\nValidation metrics saved:", results_path)

    # --------------------------------------------------------
    # FINAL FULL FEATURE MODEL
    # --------------------------------------------------------

    full_model = train_final_model(
        processed,
        y,
        FULL_FEATURES,
        full_iterations,
        "Full_Feature_CatBoost",
        "freight_full_model.cbm"
    )

    # --------------------------------------------------------
    # FINAL DECEMBER MODEL
    # --------------------------------------------------------

    december_model = train_final_model(
        processed,
        y,
        DECEMBER_FEATURES,
        december_iterations,
        "December_CatBoost",
        "freight_december_model.cbm"
    )

    # --------------------------------------------------------
    # SAVE MODEL METADATA
    # --------------------------------------------------------

    metadata = {
        "target": TARGET,
        "training_rows": len(train),
        "training_start": str(train["date"].min().date()),
        "training_end": str(train["date"].max().date()),
        "random_seed": RANDOM_SEED,
        "full_model": {
            "file": "freight_full_model.cbm",
            "features": FULL_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "iterations": full_model.tree_count_
        },
        "december_model": {
            "file": "freight_december_model.cbm",
            "features": DECEMBER_FEATURES,
            "categorical_features": CATEGORICAL_FEATURES,
            "iterations": december_model.tree_count_
        }
    }

    metadata_path = MODEL_DIR / "model_metadata.json"

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            metadata,
            f,
            indent=4
        )

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 65)

    print("Full model:", MODEL_DIR / "freight_full_model.cbm")
    print("December model:", MODEL_DIR / "freight_december_model.cbm")
    print("Metadata:", metadata_path)
    print("Metrics:", results_path)


if __name__ == "__main__":
    main()
