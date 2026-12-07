import os
import json
import joblib
import mlflow
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)

# ==================================================
# 1. CONFIGURATION
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "breast+cancer+wisconsin+diagnostic (3)"
    / "wdbc.data"
)

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "70_15_15"
MODEL_DIR = PROJECT_ROOT / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Taguchi experiment settings.
# Factors: hidden-layer size, activation, learning rate, alpha.
# This is a compact L9 orthogonal array (4 factors, 3 levels each).
# It is a Taguchi-inspired L9 design, NOT the paper's full L21 design.
TAGUCHI_LEVELS = {
    "hidden_neurons": [10, 15, 20],
    "activation": ["relu", "tanh", "logistic"],
    "learning_rate_init": [0.001, 0.01, 0.05],
    "alpha": [0.0001, 0.001, 0.01],
}

# One run for every Taguchi trial; additional seeds can be added
# for a more robust S/N analysis.
REPEATS = [42, 43, 44]

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("WDBC_Taguchi_ANN")


# ==================================================
# 2. DATASET COLUMN NAMES
# ==================================================

columns = [
    "ID", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]


# ==================================================
# 3. LOAD AND CLEAN DATA
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH, header=None, names=columns)

print("Dataset shape:", df.shape)
print("Missing values:", int(df.isnull().sum().sum()))

if df.shape != (569, 32):
    raise ValueError(
        f"Unexpected dataset shape: {df.shape}. Expected (569, 32)."
    )

if df.isnull().values.any():
    raise ValueError("Missing values found.")

print("\nOriginal diagnosis distribution:")
print(df["diagnosis"].value_counts())

# Remove patient ID and encode diagnosis: B=0, M=1.
df = df.drop(columns=["ID"])
df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})

if df["diagnosis"].isnull().any():
    raise ValueError("Unexpected diagnosis labels found.")

X = df.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="raise")
y = df["diagnosis"].astype(int)

print("\nNumber of samples:", len(X))
print("Number of input features:", X.shape[1])


# ==================================================
# 4. STRATIFIED SPLIT: 70% / 15% / 15%
# ==================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    train_size=TRAIN_RATIO,
    random_state=RANDOM_STATE,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
    random_state=RANDOM_STATE,
    stratify=y_temp
)


# ==================================================
# 5. SCALING (FIT ON TRAIN ONLY)
# ==================================================

scaler_pipeline = Pipeline([
    ("scaler", MinMaxScaler(feature_range=(-1, 1)))
])

X_train_s = scaler_pipeline.fit_transform(X_train)
X_val_s = scaler_pipeline.transform(X_val)
X_test_s = scaler_pipeline.transform(X_test)


# ==================================================
# 6. SAVE PREPROCESSED DATASETS
# ==================================================

def to_dataframe(features, target):
    result = pd.DataFrame(features, columns=X.columns)
    result["diagnosis"] = target.to_numpy()
    return result

train_df = to_dataframe(X_train_s, y_train)
val_df = to_dataframe(X_val_s, y_val)
test_df = to_dataframe(X_test_s, y_test)

train_df.to_csv(OUTPUT_DIR / "train.csv", index=False)
val_df.to_csv(OUTPUT_DIR / "validation.csv", index=False)
test_df.to_csv(OUTPUT_DIR / "test.csv", index=False)

joblib.dump(scaler_pipeline, OUTPUT_DIR / "preprocessing_pipeline.pkl")


# ==================================================
# 7. TAGUCHI L9 ORTHOGONAL ARRAY
# ==================================================

# Each row represents one experiment.
# Every factor has three levels, balanced across the 9 trials.
L9 = [
    [0, 0, 0, 0],
    [0, 1, 1, 1],
    [0, 2, 2, 2],
    [1, 0, 1, 2],
    [1, 1, 2, 0],
    [1, 2, 0, 1],
    [2, 0, 2, 1],
    [2, 1, 0, 2],
    [2, 2, 1, 0],
]

factor_names = list(TAGUCHI_LEVELS.keys())
taguchi_trials = []

for trial_number, row in enumerate(L9, start=1):
    config = {
        factor_names[i]: TAGUCHI_LEVELS[factor_names[i]][row[i]]
        for i in range(len(factor_names))
    }
    config["trial"] = trial_number
    taguchi_trials.append(config)

taguchi_results = []

print("\n========== TAGUCHI OPTIMIZATION ==========")

for config in taguchi_trials:
    validation_accuracies = []

    for seed in REPEATS:
        ann = MLPClassifier(
            hidden_layer_sizes=(config["hidden_neurons"],),
            activation=config["activation"],
            solver="adam",
            learning_rate_init=config["learning_rate_init"],
            alpha=config["alpha"],
            max_iter=1500,
            early_stopping=False,
            random_state=seed
        )

        ann.fit(X_train_s, y_train)
        val_predictions = ann.predict(X_val_s)
        val_accuracy = accuracy_score(y_val, val_predictions)
        validation_accuracies.append(val_accuracy)

    # Larger-the-better Taguchi S/N ratio:
    # S/N = -10 * log10(mean(1 / y^2))
    # Accuracy is used as the response; guard against zero.
    values = np.maximum(np.array(validation_accuracies), 1e-10)
    sn_ratio = -10 * np.log10(np.mean(1.0 / (values ** 2)))

    result = {
        **config,
        "mean_validation_accuracy": float(np.mean(validation_accuracies)),
        "std_validation_accuracy": float(np.std(validation_accuracies)),
        "sn_ratio": float(sn_ratio),
    }
    taguchi_results.append(result)

    print(
        f"Trial {config['trial']:02d} | "
        f"neurons={config['hidden_neurons']:2d}, "
        f"activation={config['activation']:9s}, "
        f"lr={config['learning_rate_init']}, "
        f"alpha={config['alpha']} | "
        f"val_accuracy={result['mean_validation_accuracy']:.4f} | "
        f"S/N={result['sn_ratio']:.4f}"
    )

taguchi_df = pd.DataFrame(taguchi_results)
taguchi_df.to_csv(OUTPUT_DIR / "taguchi_results.csv", index=False)

# Select the configuration with the highest S/N ratio.
best_result = max(taguchi_results, key=lambda item: item["sn_ratio"])
best_config = {
    key: best_result[key]
    for key in factor_names
}

print("\nBest Taguchi configuration:")
print(json.dumps(best_config, indent=4))
print("Best mean validation accuracy:",
      f"{best_result['mean_validation_accuracy']:.4f}")
print("Best S/N ratio:", f"{best_result['sn_ratio']:.4f}")


# ==================================================
# 8. FINAL ANN TRAINING
# ==================================================

# Refit the selected architecture on train + validation data.
# The test set remains untouched until final evaluation.
X_train_val_s = np.vstack([X_train_s, X_val_s])
y_train_val = pd.concat([y_train, y_val], ignore_index=True)

final_ann = MLPClassifier(
    hidden_layer_sizes=(best_config["hidden_neurons"],),
    activation=best_config["activation"],
    solver="adam",
    learning_rate_init=best_config["learning_rate_init"],
    alpha=best_config["alpha"],
    max_iter=1500,
    early_stopping=False,
    random_state=RANDOM_STATE
)

final_ann.fit(X_train_val_s, y_train_val)


# ==================================================
# 9. FINAL EVALUATION ON TEST SET
# ==================================================

test_predictions = final_ann.predict(X_test_s)
test_probabilities = final_ann.predict_proba(X_test_s)[:, 1]

test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(y_test, test_predictions, zero_division=0)
test_recall = recall_score(y_test, test_predictions, zero_division=0)
test_f1 = f1_score(y_test, test_predictions, zero_division=0)
test_auc = roc_auc_score(y_test, test_probabilities)

cm = confusion_matrix(y_test, test_predictions)

print("\n========== FINAL ANN TEST RESULTS ==========")
print(f"Accuracy : {test_accuracy:.4f}")
print(f"Precision: {test_precision:.4f}")
print(f"Recall   : {test_recall:.4f}")
print(f"F1-score : {test_f1:.4f}")
print(f"ROC-AUC  : {test_auc:.4f}")

print("\nConfusion matrix:")
print(cm)

print("\nClassification report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["Benign", "Malignant"],
    zero_division=0
))


# ==================================================
# 10. SAVE FINAL MODEL AND RESULTS
# ==================================================

model_path = MODEL_DIR / "wdbc_taguchi_ann.joblib"
joblib.dump(
    {
        "scaler": scaler_pipeline,
        "model": final_ann,
        "feature_names": list(X.columns),
        "target_mapping": {"B": 0, "M": 1},
        "best_taguchi_config": best_config,
    },
    model_path
)

metrics_path = OUTPUT_DIR / "final_test_metrics.json"
with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "accuracy": test_accuracy,
            "precision": test_precision,
            "recall": test_recall,
            "f1_score": test_f1,
            "roc_auc": test_auc,
            "confusion_matrix": cm.tolist(),
            "best_taguchi_config": best_config,
        },
        file,
        indent=4
    )


# ==================================================
# 11. MLFLOW TRACKING
# ==================================================

with mlflow.start_run(run_name="WDBC_Taguchi_ANN_Final") as run:
    mlflow.log_param("dataset", "WDBC")
    mlflow.log_param("split", "70/15/15")
    mlflow.log_param("random_state", RANDOM_STATE)
    mlflow.log_param("number_of_features", X.shape[1])
    mlflow.log_param("scaling", "MinMaxScaler(-1,1)")
    mlflow.log_param("taguchi_design", "L9_4_factors_3_levels")
    mlflow.log_param("taguchi_repeats", len(REPEATS))

    for name, value in best_config.items():
        mlflow.log_param(f"best_{name}", value)

    mlflow.log_metric("best_mean_validation_accuracy",
                      best_result["mean_validation_accuracy"])
    mlflow.log_metric("best_taguchi_sn_ratio", best_result["sn_ratio"])
    mlflow.log_metric("test_accuracy", test_accuracy)
    mlflow.log_metric("test_precision", test_precision)
    mlflow.log_metric("test_recall", test_recall)
    mlflow.log_metric("test_f1_score", test_f1)
    mlflow.log_metric("test_roc_auc", test_auc)

    mlflow.log_artifact(str(OUTPUT_DIR / "taguchi_results.csv"))
    mlflow.log_artifact(str(metrics_path))
    mlflow.log_artifact(str(OUTPUT_DIR / "train.csv"))
    mlflow.log_artifact(str(OUTPUT_DIR / "validation.csv"))
    mlflow.log_artifact(str(OUTPUT_DIR / "test.csv"))
    mlflow.log_artifact(str(OUTPUT_DIR / "preprocessing_pipeline.pkl"))
    mlflow.log_artifact(str(model_path))

    mlflow.set_tag("model_type", "ANN")
    mlflow.set_tag("optimization_method", "Taguchi")


# ==================================================
# 12. FINAL SUMMARY
# ==================================================

print("\n========== COMPLETE PIPELINE FINISHED ==========")
print("Train samples     :", len(X_train))
print("Validation samples:", len(X_val))
print("Test samples      :", len(X_test))
print("Input features    :", X.shape[1])
print("Best ANN config   :", best_config)
print(f"Test accuracy     : {test_accuracy:.4f}")

print("\nGenerated files:")
print(" - data/processed/70_15_15/train.csv")
print(" - data/processed/70_15_15/validation.csv")
print(" - data/processed/70_15_15/test.csv")
print(" - data/processed/70_15_15/preprocessing_pipeline.pkl")
print(" - data/processed/70_15_15/taguchi_results.csv")
print(" - data/processed/70_15_15/final_test_metrics.json")
print(" - models/wdbc_taguchi_ann.joblib")

print("\nData preparation, Taguchi optimization, ANN training,")
print("evaluation and MLflow tracking completed successfully!")
