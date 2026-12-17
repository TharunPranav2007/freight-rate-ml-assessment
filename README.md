
# Freight Rate Prediction – Machine Learning Engineer Assessment

## Project Overview

This project develops machine learning models to predict freight
load rates using historical shipment data.

The solution uses CatBoost Regression, feature engineering,
chronological validation and separate prediction pipelines
for the main validation dataset and December chart inputs.

## Objectives

- Explore and understand freight shipment data.
- Identify and handle data-quality issues.
- Engineer meaningful temporal and route features.
- Train and evaluate regression models.
- Generate predictions for 12,000 unseen loads.
- Generate predictions for 31 December 2025 inputs.
- Validate the required output files using the supplied scorer.

## Technology Stack

- Python
- Pandas
- NumPy
- Scikit-learn
- CatBoost
- Matplotlib
- Seaborn

## Repository Structure

```text
freight-rate-ml-assessment/
│
├── data/
├── models/
├── outputs/
├── scorer_results/
├── reports/
│
├── train.py
├── predict.py
├── score.py
├── requirements.txt
├── README.md
└── .gitignore
```

Assessment datasets and generated model binaries are kept
locally and are not included in this public repository.

## Dataset

The supplied development dataset contains 48,000 labelled
records covering January to October 2025.

The target variable is:

`posted_rate`

The assessment also supplies:

- 12,000 unseen validation loads.
- A validation prediction template.
- 31 fixed December chart inputs.

Place the assessment-provided files in the `data/` directory
using the filenames referenced by the Python scripts.

## Data Preprocessing

The preprocessing workflow includes:

- Date conversion and validation.
- Handling invalid non-positive weight values.
- Handling missing numerical values.
- Categorical feature preparation.
- Route feature engineering.
- Extraction of temporal features.

The `load_id` column is excluded from model predictors.

## Feature Engineering

The solution generates:

- Year
- Month
- Day
- Day of week
- Day of year
- Weekend indicator
- Pickup-delivery route

## Model Development

CatBoost Regressor is used for freight rate prediction.

Two model configurations are developed:

1. Full-feature CatBoost:
   Uses all features available in the main validation dataset.

2. December-compatible CatBoost:
   Uses only features available in the December chart inputs.

## Validation Strategy

An expanding-window chronological validation approach
is implemented.

| Fold | Training period | Validation period |
|---|---|---|
| 1 | January–June | July |
| 2 | January–July | August |
| 3 | January–August | September–October |

Evaluation metrics:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (R²)

## Validation Results

### Full-feature CatBoost

| Metric | Mean result |
|---|---:|
| MAE | $132.11 |
| RMSE | $629.09 |
| R² | 0.8245 |

### December-compatible CatBoost

| Metric | Mean result |
|---|---:|
| MAE | $139.86 |
| RMSE | $629.42 |
| R² | 0.8243 |

These are arithmetic averages of the three chronological
fold-level metrics, not the official Spotter score.

## Installation

Clone the repository:

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd freight-rate-ml-assessment
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Execution Instructions

### 1. Train the models

```bash
python train.py
```

This generates:

- Full-feature CatBoost model.
- December-compatible CatBoost model.
- Model metadata.
- Chronological validation metrics.
- Feature importance outputs.

### 2. Generate predictions

```bash
python predict.py
```

This generates:

- `validation_predictions.csv`
- `outputs/december_chart_inputs.csv`

### 3. Run the official scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv
```

The scorer validates the required prediction files and
generates:

`scorer_results/candidate_december.png`

## Expected Prediction Format

The validation prediction CSV must contain exactly:

```csv
load_id,predicted_rate
TE-000001,1250.50
```

The completed file must contain exactly 12,000 rows.

## Final Deliverables

- Machine learning source code.
- Dependency requirements.
- Validation prediction CSV.
- Technical assessment report.
- December prediction chart.
- Loom presentation link.

## Important Note

The provided scorer checks output structure, identifiers,
prediction validity and December input requirements.

It does not calculate the final Spotter validation accuracy
metrics. Those are calculated by Spotter after submission.
