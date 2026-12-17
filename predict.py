
"""
Freight Rate Prediction Assessment
----------------------------------
1. Load trained CatBoost models.
2. Predict all 12,000 validation records.
3. Fill the original prediction template.
4. Predict all 31 December chart records.
5. Validate and save both output files.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd

from catboost import CatBoostRegressor


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VALIDATION_FILE = DATA_DIR / "validation.csv"

TEMPLATE_FILE = (
    DATA_DIR / "validation-predictions-template.csv"
)

DECEMBER_FILE = (
    DATA_DIR / "december-chart-inputs.csv"
)

FULL_MODEL_FILE = (
    MODEL_DIR / "freight_full_model.cbm"
)

DECEMBER_MODEL_FILE = (
    MODEL_DIR / "freight_december_model.cbm"
)

METADATA_FILE = (
    MODEL_DIR / "model_metadata.json"
)

VALIDATION_OUTPUT = (
    BASE_DIR / "validation_predictions.csv"
)

DECEMBER_OUTPUT = (
    OUTPUT_DIR / "december_chart_inputs.csv"
)

EXPECTED_ROWS = 12000


# ============================================================
# 2. LOAD MODEL METADATA
# ============================================================

def load_metadata():

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_FILE}"
        )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    return metadata


# ============================================================
# 3. FEATURE ENGINEERING
# ============================================================

def preprocess_data(df):

    data = df.copy()

    # Date conversion.
    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    if data["date"].isna().any():
        raise ValueError(
            "Invalid dates found in prediction dataset."
        )

    # Handle invalid weights.
    data["weight"] = pd.to_numeric(
        data["weight"],
        errors="coerce"
    )

    data.loc[
        data["weight"] <= 0,
        "weight"
    ] = np.nan

    # Handle numerical columns.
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
    pickup = (
        data["pickup"]
        .fillna("Unknown")
        .astype(str)
    )

    delivery = (
        data["delivery"]
        .fillna("Unknown")
        .astype(str)
    )

    data["route"] = pickup + "_" + delivery

    # Categorical features.
    categorical_columns = [
        "pickup",
        "delivery",
        "equipment",
        "route"
    ]

    for col in categorical_columns:

        data[col] = (
            data[col]
            .fillna("Unknown")
            .astype(str)
        )

    return data


# ============================================================
# 4. LOAD CATBOOST MODEL
# ============================================================

def load_model(model_path):

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run train.py first."
        )

    model = CatBoostRegressor()

    model.load_model(str(model_path))

    return model


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

def generate_predictions(
    model,
    processed_data,
    features,
    dataset_name
):

    missing_features = (
        set(features) - set(processed_data.columns)
    )

    if missing_features:
        raise ValueError(
            f"{dataset_name} missing features: "
            f"{sorted(missing_features)}"
        )

    X = processed_data[features]

    predictions = model.predict(X)

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    if len(predictions) != len(processed_data):
        raise ValueError(
            f"Incorrect prediction count for {dataset_name}."
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            f"Non-finite predictions in {dataset_name}."
        )

    if (predictions <= 0).any():
        raise ValueError(
            f"Non-positive predictions in {dataset_name}. "
            "Investigate the model before submission."
        )

    print(
        f"{dataset_name}: {len(predictions):,} "
        "predictions generated."
    )

    return predictions


# ============================================================
# 6. VALIDATION DATA PREDICTIONS
# ============================================================

def predict_validation(
    full_model,
    full_features
):

    print("\n" + "=" * 60)
    print("GENERATING VALIDATION PREDICTIONS")
    print("=" * 60)

    # Load validation dataset.
    validation = pd.read_csv(
        VALIDATION_FILE
    )

    if len(validation) != EXPECTED_ROWS:
        raise ValueError(
            f"Expected {EXPECTED_ROWS} validation rows, "
            f"found {len(validation)}."
        )

    if validation["load_id"].isna().any():
        raise ValueError(
            "Validation dataset contains missing IDs."
        )

    if validation["load_id"].duplicated().any():
        raise ValueError(
            "Validation dataset contains duplicate IDs."
        )

    # Preprocess validation data.
    processed = preprocess_data(
        validation
    )

    # Generate predictions.
    predictions = generate_predictions(
        full_model,
        processed,
        full_features,
        "Validation dataset"
    )

    # Load original template.
    template = pd.read_csv(
        TEMPLATE_FILE
    )

    if list(template.columns) != [
        "load_id",
        "predicted_rate"
    ]:
        raise ValueError(
            "Incorrect validation template columns."
        )

    if len(template) != EXPECTED_ROWS:
        raise ValueError(
            "Incorrect validation template row count."
        )

    if template["load_id"].isna().any():
        raise ValueError(
            "Template contains missing IDs."
        )

    if template["load_id"].duplicated().any():
        raise ValueError(
            "Template contains duplicate IDs."
        )

    # Build prediction mapping.
    prediction_mapping = pd.Series(
        predictions,
        index=validation["load_id"]
    )

    # Preserve original template order.
    result = template[["load_id"]].copy()

    result["predicted_rate"] = (
        result["load_id"].map(
            prediction_mapping
        )
    )

    # Final output validation.
    if result["predicted_rate"].isna().any():
        raise ValueError(
            "Some validation IDs have no prediction."
        )

    if not np.isfinite(
        result["predicted_rate"]
    ).all():
        raise ValueError(
            "Invalid validation prediction values."
        )

    if (result["predicted_rate"] <= 0).any():
        raise ValueError(
            "Non-positive validation predictions."
        )

    if set(result["load_id"]) != set(validation["load_id"]):
        raise ValueError(
            "Validation IDs do not match the template."
        )

    if list(result.columns) != [
        "load_id",
        "predicted_rate"
    ]:
        raise ValueError(
            "Incorrect prediction output columns."
        )

    # Save final CSV.
    result.to_csv(
        VALIDATION_OUTPUT,
        index=False
    )

    print("\nVALIDATION OUTPUT")
    print("-----------------")
    print("Rows:", len(result))
    print("Columns:", list(result.columns))
    print("Missing predictions:",
          result["predicted_rate"].isna().sum())
    print("Minimum predicted rate:",
          round(result["predicted_rate"].min(), 2))
    print("Maximum predicted rate:",
          round(result["predicted_rate"].max(), 2))
    print("Saved:", VALIDATION_OUTPUT)

    return result


# ============================================================
# 7. DECEMBER CHART PREDICTIONS
# ============================================================

def predict_december(
    december_model,
    december_features
):

    print("\n" + "=" * 60)
    print("GENERATING DECEMBER PREDICTIONS")
    print("=" * 60)

    # Load original December inputs.
    december = pd.read_csv(
        DECEMBER_FILE
    )

    original_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate"
    ]

    if list(december.columns) != original_columns:
        raise ValueError(
            "Incorrect December input columns or column order."
        )

    if len(december) != 31:
        raise ValueError(
            "December dataset must contain exactly 31 rows."
        )

    # Preprocess December dataset.
    processed = preprocess_data(
        december
    )

    # Generate predictions.
    predictions = generate_predictions(
        december_model,
        processed,
        december_features,
        "December dataset"
    )

    # Fill only predicted_rate.
    result = december.copy()

    result["predicted_rate"] = predictions

    # Validate dates.
    result["date"] = pd.to_datetime(
        result["date"],
        errors="coerce"
    )

    expected_dates = set(
        pd.date_range(
            "2025-12-01",
            "2025-12-31",
            freq="D"
        )
    )

    if result["date"].duplicated().any():
        raise ValueError(
            "Duplicate dates in December dataset."
        )

    if set(result["date"]) != expected_dates:
        raise ValueError(
            "December dates do not match the required period."
        )

    # Check fixed assessment inputs.
    if not result["pickup"].eq("Lexington").all():
        raise ValueError("Incorrect December pickup.")

    if not result["delivery"].eq("Fort Wayne").all():
        raise ValueError("Incorrect December delivery.")

    if not np.isclose(
        result["distance"].astype(float),
        360.0
    ).all():
        raise ValueError("Incorrect December distance.")

    if not result["equipment"].eq("Dry Van").all():
        raise ValueError("Incorrect December equipment.")

    if not np.isclose(
        result["weight"].astype(float),
        32000.0
    ).all():
        raise ValueError("Incorrect December weight.")

    if not np.isfinite(
        result["predicted_rate"]
    ).all():
        raise ValueError(
            "Invalid December predicted rates."
        )

    if (result["predicted_rate"] <= 0).any():
        raise ValueError(
            "Non-positive December predictions."
        )

    # Sort by date.
    result = result.sort_values(
        "date"
    ).reset_index(drop=True)

    # Restore required date representation.
    result["date"] = result["date"].dt.strftime(
        "%Y-%m-%d"
    )

    # Preserve exact seven-column structure.
    result = result[original_columns]

    # Save to outputs instead of overwriting original input.
    result.to_csv(
        DECEMBER_OUTPUT,
        index=False
    )

    print("\nDECEMBER OUTPUT")
    print("----------------")
    print("Rows:", len(result))
    print("Columns:", list(result.columns))
    print("Missing predictions:",
          result["predicted_rate"].isna().sum())
    print("Saved:", DECEMBER_OUTPUT)

    print("\nDecember prediction summary:")
    print(
        result["predicted_rate"].describe()
    )

    return result


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

def main():

    print("\nFREIGHT RATE PREDICTION")
    print("======================")

    # Check required files.
    required_files = [
        VALIDATION_FILE,
        TEMPLATE_FILE,
        DECEMBER_FILE,
        FULL_MODEL_FILE,
        DECEMBER_MODEL_FILE,
        METADATA_FILE
    ]

    for file in required_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Required file missing: {file}"
            )

    # Load metadata.
    metadata = load_metadata()

    full_features = metadata[
        "full_model"
    ]["features"]

    december_features = metadata[
        "december_model"
    ]["features"]

    # Load trained models.
    full_model = load_model(
        FULL_MODEL_FILE
    )

    december_model = load_model(
        DECEMBER_MODEL_FILE
    )

    print("\nModels loaded successfully.")

    # Generate validation predictions.
    validation_result = predict_validation(
        full_model,
        full_features
    )

    # Generate December predictions.
    december_result = predict_december(
        december_model,
        december_features
    )

    print("\n" + "=" * 60)
    print("PREDICTION GENERATION COMPLETED")
    print("=" * 60)

    print(
        "Validation predictions:",
        len(validation_result)
    )

    print(
        "December predictions:",
        len(december_result)
    )

    print("\nOutput files:")
    print(VALIDATION_OUTPUT)
    print(DECEMBER_OUTPUT)


if __name__ == "__main__":
    main()
