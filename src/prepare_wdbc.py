"""
==========================================================================
 pipeline_wdbc_wpbc.py  (v4)
 Unified pipeline: WDBC (unchanged) + WPBC (all improvements)

 CHANGELOG v4 (WPBC only):
    Threshold: 0.50 recommended, OOF-optimized reported for comparison
    Multi-split evaluation: 10 random stratified splits (mean ± std)
    Feature selection: k ∈ {0, 8, 12, 16, 20} — full comparison
    VotingClassifier: GaussianNB + LogisticRegression + ExtraTrees
    Feature selection stability: frequency across 25 CV folds
    10 models + Voting = 11 models, 3 strategies — kept
    WDBC section — 100% unchanged (bit-for-bit identical)

 USAGE:
     python src/pipeline_wdbc_wpbc.py                    # full WPBC
     python src/pipeline_wdbc_wpbc.py --fast             # quick (10 folds)
     python src/pipeline_wdbc_wpbc.py --fast --fast-fs   # very quick
     python src/pipeline_wdbc_wpbc.py --only-wdbc        # WDBC only
     python src/pipeline_wdbc_wpbc.py --only-wpbc        # WPBC only

 RUNTIME (full): ~25-30 min. --fast: ~10-12 min. --fast --fast-fs: ~5 min.
==========================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # backend non interactif, adapté aux pipelines
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
    VotingClassifier,
)
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    classification_report, confusion_matrix, f1_score, make_scorer,
    matthews_corrcoef, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
    cross_val_predict, cross_validate, train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
sns.set_theme(style="whitegrid")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==========================================================================
#  PART A — WDBC PIPELINE  (UNCHANGED — bit-for-bit identical to prepare_wdbc.py)
# ==========================================================================

def run_wdbc_pipeline():
    """WDBC — Taguchi L9 + ANN. Logic IDENTICAL to prepare_wdbc.py."""
    import mlflow

    DATA_PATH = (PROJECT_ROOT / "data" / "raw" /
                 "breast+cancer+wisconsin+diagnostic (3)" / "wdbc.data")
    OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "70_15_15"
    MODEL_DIR = PROJECT_ROOT / "models"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    RANDOM_STATE = 42
    TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15

    TAGUCHI_LEVELS = {
        "hidden_neurons": [10, 15, 20],
        "activation": ["relu", "tanh", "logistic"],
        "learning_rate_init": [0.001, 0.01, 0.05],
        "alpha": [0.0001, 0.001, 0.01],
    }
    REPEATS = [42, 43, 44]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("WDBC_Taguchi_ANN")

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
        "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
    ]

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH, header=None, names=columns)
    print("Dataset shape:", df.shape)
    print("Missing values:", int(df.isnull().sum().sum()))

    if df.shape != (569, 32):
        raise ValueError(f"Unexpected dataset shape: {df.shape}. Expected (569, 32).")
    if df.isnull().values.any():
        raise ValueError("Missing values found.")

    print("\nOriginal diagnosis distribution:")
    print(df["diagnosis"].value_counts())

    df = df.drop(columns=["ID"])
    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})
    if df["diagnosis"].isnull().any():
        raise ValueError("Unexpected diagnosis labels found.")

    X = df.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="raise")
    y = df["diagnosis"].astype(int)
    print("\nNumber of samples:", len(X))
    print("Number of input features:", X.shape[1])

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=TRAIN_RATIO, random_state=RANDOM_STATE, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp,
        test_size=TEST_RATIO / (VAL_RATIO + TEST_RATIO),
        random_state=RANDOM_STATE, stratify=y_temp)

    scaler_pipeline = Pipeline([("scaler", MinMaxScaler(feature_range=(-1, 1)))])
    X_train_s = scaler_pipeline.fit_transform(X_train)
    X_val_s = scaler_pipeline.transform(X_val)
    X_test_s = scaler_pipeline.transform(X_test)

    def to_dataframe(features, target):
        result = pd.DataFrame(features, columns=X.columns)
        result["diagnosis"] = target.to_numpy()
        return result

    to_dataframe(X_train_s, y_train).to_csv(OUTPUT_DIR / "train.csv", index=False)
    to_dataframe(X_val_s, y_val).to_csv(OUTPUT_DIR / "validation.csv", index=False)
    to_dataframe(X_test_s, y_test).to_csv(OUTPUT_DIR / "test.csv", index=False)
    joblib.dump(scaler_pipeline, OUTPUT_DIR / "preprocessing_pipeline.pkl")

    L9 = [[0,0,0,0],[0,1,1,1],[0,2,2,2],
          [1,0,1,2],[1,1,2,0],[1,2,0,1],
          [2,0,2,1],[2,1,0,2],[2,2,1,0]]
    factor_names = list(TAGUCHI_LEVELS.keys())
    taguchi_trials = []
    for trial_number, row in enumerate(L9, start=1):
        config = {factor_names[i]: TAGUCHI_LEVELS[factor_names[i]][row[i]]
                  for i in range(len(factor_names))}
        config["trial"] = trial_number
        taguchi_trials.append(config)

    taguchi_results = []
    print("\n========== TAGUCHI OPTIMIZATION ==========")
    for config in taguchi_trials:
        validation_accuracies = []
        for seed in REPEATS:
            ann = MLPClassifier(
                hidden_layer_sizes=(config["hidden_neurons"],),
                activation=config["activation"], solver="adam",
                learning_rate_init=config["learning_rate_init"],
                alpha=config["alpha"], max_iter=1500,
                early_stopping=False, random_state=seed)
            ann.fit(X_train_s, y_train)
            validation_accuracies.append(
                accuracy_score(y_val, ann.predict(X_val_s)))
        values = np.maximum(np.array(validation_accuracies), 1e-10)
        sn_ratio = -10 * np.log10(np.mean(1.0 / (values ** 2)))
        result = {**config,
                  "mean_validation_accuracy": float(np.mean(validation_accuracies)),
                  "std_validation_accuracy": float(np.std(validation_accuracies)),
                  "sn_ratio": float(sn_ratio)}
        taguchi_results.append(result)
        print(f"Trial {config['trial']:02d} | "
              f"neurons={config['hidden_neurons']:2d}, "
              f"activation={config['activation']:9s}, "
              f"lr={config['learning_rate_init']}, "
              f"alpha={config['alpha']} | "
              f"val_accuracy={result['mean_validation_accuracy']:.4f} | "
              f"S/N={result['sn_ratio']:.4f}")

    pd.DataFrame(taguchi_results).to_csv(OUTPUT_DIR / "taguchi_results.csv", index=False)

    best_result = max(taguchi_results, key=lambda item: item["sn_ratio"])
    best_config = {key: best_result[key] for key in factor_names}
    print("\nBest Taguchi configuration:")
    print(json.dumps(best_config, indent=4))
    print("Best mean validation accuracy:",
          f"{best_result['mean_validation_accuracy']:.4f}")
    print("Best S/N ratio:", f"{best_result['sn_ratio']:.4f}")

    X_train_val_s = np.vstack([X_train_s, X_val_s])
    y_train_val = pd.concat([y_train, y_val], ignore_index=True)
    final_ann = MLPClassifier(
        hidden_layer_sizes=(best_config["hidden_neurons"],),
        activation=best_config["activation"], solver="adam",
        learning_rate_init=best_config["learning_rate_init"],
        alpha=best_config["alpha"], max_iter=1500,
        early_stopping=False, random_state=RANDOM_STATE)
    final_ann.fit(X_train_val_s, y_train_val)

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
    print(classification_report(y_test, test_predictions,
                                target_names=["Benign", "Malignant"],
                                zero_division=0))

    model_path = MODEL_DIR / "wdbc_taguchi_ann.joblib"
    joblib.dump({
        "scaler": scaler_pipeline, "model": final_ann,
        "feature_names": list(X.columns),
        "target_mapping": {"B": 0, "M": 1},
        "best_taguchi_config": best_config}, model_path)

    metrics_path = OUTPUT_DIR / "final_test_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "accuracy": test_accuracy, "precision": test_precision,
            "recall": test_recall, "f1_score": test_f1, "roc_auc": test_auc,
            "confusion_matrix": cm.tolist(),
            "best_taguchi_config": best_config}, f, indent=4)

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

    print("\n========== WDBC PIPELINE FINISHED ==========")
    print("Train samples     :", len(X_train))
    print("Validation samples:", len(X_val))
    print("Test samples      :", len(X_test))
    print("Input features    :", X.shape[1])
    print("Best ANN config   :", best_config)
    print(f"Test accuracy     : {test_accuracy:.4f}")
    return {"best_config": best_config, "test_accuracy": test_accuracy,
            "test_f1": test_f1, "test_auc": test_auc}


# ==========================================================================
#  PART B — WPBC PIPELINE  (v4 — all improvements)
# ==========================================================================

DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "breast+cancer+wisconsin+prognostic" / "wpbc.data",
    PROJECT_ROOT / "data" / "raw" / "wpbc.data",
    Path.cwd() / "breast+cancer+wisconsin+prognostic" / "wpbc.data",
    Path.cwd() / "wpbc.data",
    Path.cwd().parent / "data" / "raw" / "breast+cancer+wisconsin+prognostic" / "wpbc.data",
]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "wpbc"
FIG_DIR = PROJECT_ROOT / "reports" / "figures_wpbc"
MODEL_DIR = PROJECT_ROOT / "models"

RANDOM_STATE = 42

TARGET_MODE = "horizon"
HORIZON = 24

TEST_SIZE = 0.20
CV_SPLITS = 5
CV_REPEATS = 5
NESTED_OUTER_REPEATS = 2
TUNE_TOP_K = 2
MULTI_SPLIT_N = 10              #  10 random splits for stability

IMPUTER_CANDIDATES = [
    "mean", "median",
    "knn_k3", "knn_k5", "knn_k7", "knn_k10",
    "tree_d3", "tree_d5",
    "forest",
]
IMPUTE_TEST_COLUMNS = ["lymph_node_status", "tumor_size"]
IMPUTE_MASK_FRAC = 0.15
IMPUTE_REPEATS = 30

#  Full feature selection sweep as default; --fast-fs reduces to [0, 12]
FEATURE_SELECTION_OPTIONS = [0, 8, 12, 16, 20]
FEATURE_SELECTION_OPTIONS_FAST = [0, 12]

STRATEGIES = ["none", "class_weight", "smote"]
SELECTION_METRICS = ["f1", "roc_auc", "average_precision", "recall"]

#  Threshold policy
RECOMMENDED_THRESHOLD = 0.50

USE_MLFLOW = True
MLFLOW_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT = "WPBC_Recurrence_BO5"

WPBC_COLUMNS = [
    "ID", "outcome", "time",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean",
    "smoothness_mean", "compactness_mean", "concavity_mean",
    "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se",
    "smoothness_se", "compactness_se", "concavity_se",
    "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst",
    "smoothness_worst", "compactness_worst", "concavity_worst",
    "concave_points_worst", "symmetry_worst", "fractal_dimension_worst",
    "tumor_size", "lymph_node_status",
]

SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "mcc": make_scorer(matthews_corrcoef),
}
METRIC_ORDER = ["accuracy", "balanced_accuracy", "precision", "recall",
                "f1", "roc_auc", "average_precision", "mcc"]


def _ensure_dirs():
    for d in (OUTPUT_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _finish(fig, name, show):
    _ensure_dirs()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)


def _banner(text):
    print("\n" + "=" * 70 + f"\n {text}\n" + "=" * 70)


# ---- B.1 load ------------------------------------------------------------
def find_data_path(path=None) -> Path:
    if path is not None:
        return Path(path)
    if os.environ.get("WPBC_PATH"):
        return Path(os.environ["WPBC_PATH"])
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "wpbc.data not found. Searched:\n  "
        + "\n  ".join(str(c) for c in DATA_CANDIDATES))


def load_wpbc(path=None, check_integrity=True) -> pd.DataFrame:
    df = pd.read_csv(find_data_path(path), header=None,
                     names=WPBC_COLUMNS, na_values="?")
    if check_integrity:
        assert df.shape == (198, 35), f"Unexpected shape: {df.shape}"
        assert df["outcome"].value_counts().to_dict() == {"N": 151, "R": 47}, \
            "Unexpected class counts"
    return df


# ---- B.2 target ----------------------------------------------------------
def horizon_sensitivity(df, horizons=(12, 24, 36, 48, 60)):
    rows = []
    for h in horizons:
        pos = int(((df["outcome"] == "R") & (df["time"] <= h)).sum())
        neg = int((df["time"] > h).sum())
        cens = int(((df["outcome"] == "N") & (df["time"] <= h)).sum())
        rows.append({"horizon (months)": h, "positive": pos, "negative": neg,
                     "censored (excluded)": cens, "usable cases": pos + neg,
                     "% positive": round(100 * pos / max(pos + neg, 1), 1)})
    return pd.DataFrame(rows)


def build_target(df, mode=TARGET_MODE, horizon=HORIZON):
    d = df.copy()
    if mode == "horizon":
        def label(row):
            if row["time"] > horizon:
                return 0
            if row["outcome"] == "R":
                return 1
            return np.nan
        d["target"] = d.apply(label, axis=1)
        d = d.dropna(subset=["target"]).copy()
        d["target"] = d["target"].astype(int)
    elif mode == "outcome":
        d["target"] = (d["outcome"] == "R").astype(int)
    else:
        raise ValueError("mode must be 'horizon' or 'outcome'")
    return d.reset_index(drop=True), d["target"].reset_index(drop=True)


# ---- B.3 features --------------------------------------------------------
LEAKAGE_COLUMNS = ["ID", "outcome", "time", "target"]


def get_features(df_model):
    return df_model.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df_model.columns])


# ---- B.4 split -----------------------------------------------------------
def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=random_state)


# ---- B.5 quality ---------------------------------------------------------
def quality_report(X, y):
    miss = X.isna().sum()
    return {
        "n_samples": len(X),
        "n_features": X.shape[1],
        "n_missing_total": int(miss.sum()),
        "missing_by_column": miss[miss > 0].to_dict(),
        "n_duplicated_rows": int(X.duplicated().sum()),
        "n_negative_values": int((X.select_dtypes("number") < 0).sum().sum()),
        "class_counts": y.value_counts().sort_index().to_dict(),
        "positive_rate_%": round(100 * float(y.mean()), 1),
    }


def outlier_report(X, k=1.5):
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    n_out = ((X < low) | (X > high)).sum()
    return pd.DataFrame({
        "n_outliers": n_out,
        "% outliers": (100 * n_out / len(X)).round(1),
        "skewness": X.skew().round(2),
    }).sort_values("n_outliers", ascending=False)


def plot_outliers(X, top=12, show=True):
    rep = outlier_report(X).head(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=rep["n_outliers"], y=rep.index, color="steelblue", ax=ax)
    ax.set_title("Features with the most IQR outliers (kept, not removed)")
    ax.set_xlabel("Number of outliers")
    fig.tight_layout()
    _finish(fig, "01_outliers_kept", show)
    return rep


# ---- B.6 imputers --------------------------------------------------------
def make_imputer(name, random_state=RANDOM_STATE):
    if name in ("mean", "median"):
        return SimpleImputer(strategy=name)
    if name.startswith("knn_k"):
        return KNNImputer(n_neighbors=int(name.replace("knn_k", "")))
    if name.startswith("tree_d"):
        depth = int(name.replace("tree_d", ""))
        return IterativeImputer(
            estimator=DecisionTreeRegressor(max_depth=depth, min_samples_leaf=5,
                                            random_state=random_state),
            max_iter=10, initial_strategy="median", random_state=random_state)
    if name == "forest":
        return IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=30, min_samples_leaf=3,
                                            n_jobs=1, random_state=random_state),
            max_iter=3, initial_strategy="median", random_state=random_state)
    raise ValueError(f"Unknown imputer: {name}")


def evaluate_imputers(X_train, names=IMPUTER_CANDIDATES,
                      columns=IMPUTE_TEST_COLUMNS, n_repeats=IMPUTE_REPEATS,
                      mask_frac=IMPUTE_MASK_FRAC, random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    rows = []
    for col in columns:
        j = X_train.columns.get_loc(col)
        observed = np.flatnonzero(X_train[col].notna().to_numpy())
        col_std = X_train[col].std()
        n_mask = max(3, int(mask_frac * len(observed)))
        for rep in range(n_repeats):
            masked = rng.choice(observed, n_mask, replace=False)
            Xm = X_train.copy()
            truth = Xm.iloc[masked, j].to_numpy().copy()
            Xm.iloc[masked, j] = np.nan
            scaler = StandardScaler().fit(Xm)
            Xs = scaler.transform(Xm)
            for name in names:
                imp = make_imputer(name, random_state)
                Xi = scaler.inverse_transform(imp.fit_transform(Xs))
                pred = Xi[masked, j]
                err = pred - truth
                rmse = float(np.sqrt(np.mean(err ** 2)))
                rows.append({"column": col, "repeat": rep, "imputer": name,
                             "rmse": rmse, "mae": float(np.mean(np.abs(err))),
                             "nrmse": rmse / col_std})
    return pd.DataFrame(rows)


def summarize_imputers(raw, baseline="median"):
    pivot = raw.pivot_table(index=["column", "repeat"], columns="imputer", values="nrmse")
    out = raw.groupby("imputer").agg(nrmse_mean=("nrmse", "mean"),
                                     nrmse_std=("nrmse", "std"),
                                     mae_mean=("mae", "mean"),
                                     rmse_mean=("rmse", "mean"))
    pvals = {}
    for name in pivot.columns:
        if name == baseline:
            pvals[name] = np.nan
            continue
        try:
            pvals[name] = stats.wilcoxon(pivot[name], pivot[baseline]).pvalue
        except ValueError:
            pvals[name] = np.nan
    out[f"p_vs_{baseline}"] = pd.Series(pvals)
    return out.sort_values("nrmse_mean").round(4)


BASELINE_IMPUTERS = ("mean", "median")


def choose_imputer(summary, model_based_only=True):
    pool = summary.drop(index=list(BASELINE_IMPUTERS), errors="ignore") \
        if model_based_only else summary
    best = pool["nrmse_mean"].idxmin()
    overall = summary["nrmse_mean"].idxmin()
    if overall != best:
        print(f"Note: baseline '{overall}' has a lower error than '{best}' "
              f"({summary.loc[overall, 'nrmse_mean']:.3f} vs "
              f"{summary.loc[best, 'nrmse_mean']:.3f}).")
    return best


def plot_imputer_comparison(summary, show=True):
    s = summary.sort_values("nrmse_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["seagreen" if i == 0 else "steelblue" for i in range(len(s))]
    ax.barh(s.index[::-1], s["nrmse_mean"][::-1], xerr=s["nrmse_std"][::-1],
            color=colors[::-1], alpha=0.9)
    ax.set_xlabel("NRMSE (lower is better)")
    ax.set_title("Imputation error on artificially masked known values")
    fig.tight_layout()
    _finish(fig, "02_imputer_comparison", show)


# ---- B.7 pipelines (10 models + Voting) ----------------------------------
# MODEL_SPECS: name -> (estimator_class, params, supports_class_weight)
# For "Voting", class is None and third element is the string "special".
MODEL_SPECS = {
    "LogisticRegression": (LogisticRegression, dict(max_iter=5000), True),
    "SVM_RBF":            (SVC, dict(kernel="rbf", probability=True), True),
    "RandomForest":       (RandomForestClassifier, dict(n_estimators=200, n_jobs=1), True),
    "GradientBoosting":   (GradientBoostingClassifier, dict(), False),
    "ANN_MLP":            (MLPClassifier, dict(hidden_layer_sizes=(15,), max_iter=2000), False),
    "KNN":                (KNeighborsClassifier, dict(n_neighbors=5), False),
    "ExtraTrees":         (ExtraTreesClassifier, dict(n_estimators=200, n_jobs=1), True),
    "AdaBoost":           (AdaBoostClassifier, dict(n_estimators=100), False),
    "GaussianNB":         (GaussianNB, dict(), False),
    "DecisionTree":       (DecisionTreeClassifier, dict(max_depth=5), True),
    "Voting":             (None, dict(), "special"),    #  11th model
}

PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "SVM_RBF":            {"clf__C": [0.1, 1, 10],
                           "clf__gamma": ["scale", 0.01, 0.001]},
    "RandomForest":       {"clf__max_depth": [None, 3, 5],
                           "clf__min_samples_leaf": [1, 3, 5],
                           "clf__max_features": ["sqrt", 0.3]},
    "GradientBoosting":   {"clf__n_estimators": [100, 200],
                           "clf__learning_rate": [0.03, 0.1],
                           "clf__max_depth": [2, 3],
                           "clf__subsample": [0.8, 1.0]},
    "ANN_MLP":            {"clf__hidden_layer_sizes": [(5,), (10,), (15,), (20,)],
                           "clf__alpha": [1e-4, 1e-3, 1e-2, 1e-1],
                           "clf__learning_rate_init": [0.001, 0.01]},
    "KNN":                {"clf__n_neighbors": [3, 5, 7, 10, 15],
                           "clf__weights": ["uniform", "distance"]},
    "ExtraTrees":         {"clf__max_depth": [None, 3, 5, 10],
                           "clf__min_samples_leaf": [1, 3, 5],
                           "clf__max_features": ["sqrt", 0.3]},
    "AdaBoost":           {"clf__n_estimators": [50, 100, 200],
                           "clf__learning_rate": [0.1, 0.5, 1.0]},
    "GaussianNB":         {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
    "DecisionTree":       {"clf__max_depth": [3, 5, 7, 10],
                           "clf__min_samples_leaf": [1, 3, 5]},
    "Voting":             {"clf__weights": [None, [1, 1, 1], [2, 1, 2], [1, 1, 2]]},
}


def _get_strategies_for(model_name):
    """Return valid imbalance strategies for the given model."""
    _, _, supports_cw = MODEL_SPECS[model_name]
    if supports_cw == "special":
        # Voting: base models are already class_weight='balanced' internally.
        # Only 'none' (no outer SMOTE) and 'smote' (outer SMOTE) are meaningful.
        return ["none", "smote"]
    if supports_cw:
        return STRATEGIES
    return [s for s in STRATEGIES if s != "class_weight"]


def build_voting_pipeline(strategy="none", imputer_name="median",
                          k_features=0, random_state=RANDOM_STATE):
    """
     Soft Voting: GaussianNB + LogisticRegression + ExtraTrees.
    LR and ET use class_weight='balanced' internally; GNB is inherently
    tolerant to imbalance. Outer strategy is 'none' (no SMOTE) or 'smote'.
    """
    steps = [("scaler", StandardScaler()),
             ("imputer", make_imputer(imputer_name, random_state))]
    if k_features and k_features > 0:
        steps.append(("select", SelectKBest(f_classif, k=k_features)))
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=random_state)))
    steps.append(("clf", VotingClassifier(
        estimators=[
            ("gnb", GaussianNB()),
            ("lr", LogisticRegression(max_iter=5000, class_weight="balanced",
                                       random_state=random_state)),
            ("et", ExtraTreesClassifier(n_estimators=200, n_jobs=1,
                                         class_weight="balanced",
                                         random_state=random_state)),
        ],
        voting="soft",
    )))
    return ImbPipeline(steps)


def build_pipeline(model_name, strategy="none", imputer_name="median",
                   k_features=0, random_state=RANDOM_STATE, dummy=False):
    """scaler -> imputer -> [select top-k] -> [SMOTE] -> classifier"""
    if model_name == "Voting":
        return build_voting_pipeline(strategy, imputer_name,
                                      k_features, random_state)
    steps = [("scaler", StandardScaler()),
             ("imputer", make_imputer(imputer_name, random_state))]
    if k_features and k_features > 0:
        steps.append(("select", SelectKBest(f_classif, k=k_features)))
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=random_state)))
    if dummy:
        steps.append(("clf", DummyClassifier(strategy="prior")))
        return ImbPipeline(steps)
    cls, params, supports_cw = MODEL_SPECS[model_name]
    params = dict(params)
    if strategy == "class_weight":
        if not supports_cw:
            raise ValueError(f"{model_name} does not support class_weight")
        params["class_weight"] = "balanced"
    if "random_state" in cls().get_params():
        params["random_state"] = random_state
    steps.append(("clf", cls(**params)))
    return ImbPipeline(steps)


# ---- B.8 CV grid ---------------------------------------------------------
def make_cv(n_repeats=CV_REPEATS, n_splits=CV_SPLITS,
            random_state=RANDOM_STATE):
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=random_state)


def run_cv_grid(X_train, y_train, imputer_name, n_repeats=CV_REPEATS,
                n_jobs=1, verbose=True, feature_selection_options=None):
    if feature_selection_options is None:
        feature_selection_options = FEATURE_SELECTION_OPTIONS
    cv = make_cv(n_repeats)

    configs = [("Dummy (baseline)", "none", True)]
    for model_name in MODEL_SPECS:
        for strategy in _get_strategies_for(model_name):
            configs.append((model_name, strategy, False))

    rows = []
    total = len(configs) * len(feature_selection_options)
    i = 0
    for k in feature_selection_options:
        for model_name, strategy, dummy in configs:
            i += 1
            t0 = time.time()
            pipe = build_pipeline(
                model_name if not dummy else "LogisticRegression",
                strategy, imputer_name, k_features=k, dummy=dummy)
            res = cross_validate(pipe, X_train, y_train, cv=cv,
                                 scoring=SCORING, n_jobs=n_jobs,
                                 error_score=np.nan)
            for fold in range(len(res["test_f1"])):
                row = {"model": model_name, "strategy": strategy,
                       "k_features": k, "fold": fold}
                for metric in METRIC_ORDER:
                    row[metric] = res[f"test_{metric}"][fold]
                rows.append(row)
            if verbose:
                k_str = "all" if k == 0 else str(k)
                print(f"  [{i:3d}/{total}] {model_name:<18s} | "
                      f"{strategy:<12s} | k={k_str:<4s} | "
                      f"F1={np.nanmean(res['test_f1']):.3f}  "
                      f"AUC={np.nanmean(res['test_roc_auc']):.3f}  "
                      f"({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows)


def summarize_cv(cv_folds, metrics=SELECTION_METRICS):
    g = cv_folds.groupby(["model", "strategy", "k_features"])[METRIC_ORDER]
    mean, std = g.mean(), g.std()
    summ = mean.copy()
    for m in METRIC_ORDER:
        summ[f"{m}_std"] = std[m]
    real = summ[summ.index.get_level_values("model") != "Dummy (baseline)"].copy()
    ranks = real[metrics].rank(ascending=False, method="average")
    real["rank_score"] = ranks.mean(axis=1)
    summ["rank_score"] = real["rank_score"]
    return summ.reset_index().sort_values(["rank_score"], na_position="last")


def select_best_config(summary):
    real = summary[summary["model"] != "Dummy (baseline)"]
    idx = real.groupby("model")["rank_score"].idxmin()
    return real.loc[idx].sort_values("rank_score").reset_index(drop=True)


def rank_models(best_per_model, metrics=SELECTION_METRICS):
    d = best_per_model.copy()
    d["final_rank_score"] = d[metrics].rank(ascending=False).mean(axis=1)
    return d.sort_values("final_rank_score").reset_index(drop=True)


def fs_comparison(summary):
    real = summary[summary["model"] != "Dummy (baseline)"]
    best_per_mfs = real.loc[
        real.groupby(["model", "k_features"])["rank_score"].idxmin()
    ]
    out = best_per_mfs.groupby("k_features").agg(
        n_models=("model", "count"),
        mean_rank_score=("rank_score", "mean"),
        mean_f1=("f1", "mean"),
        mean_roc_auc=("roc_auc", "mean"),
        mean_recall=("recall", "mean"),
        mean_average_precision=("average_precision", "mean"),
    ).sort_values("mean_rank_score")
    return out.round(3)


def plot_fs_comparison(summary, show=True):
    real = summary[summary["model"] != "Dummy (baseline)"]
    best_per_mfs = real.loc[
        real.groupby(["model", "k_features"])["rank_score"].idxmin()
    ]
    pivot = best_per_mfs.pivot(index="model", columns="k_features", values="f1")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
    ax.set_title("Best F1 per model × k_features (best strategy each)")
    ax.set_xlabel("k_features (0 = all 32 features)")
    ax.set_ylabel("")
    fig.tight_layout()
    _finish(fig, "03b_fs_comparison", show)


# ----  NEW: Feature Selection Stability ---------------------------------
def feature_selection_stability(X, y, k=12, n_repeats=CV_REPEATS,
                                 n_splits=CV_SPLITS, random_state=RANDOM_STATE):
    """
    Measure how often each feature is selected by SelectKBest across CV folds.
    A frequency of 1.0 = selected in every fold (stable). Lower = unstable.
    """
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                  random_state=random_state)
    counts = pd.Series(0, index=X.columns, dtype=int)
    total = 0
    for train_idx, _ in cv.split(X, y):
        Xf, yf = X.iloc[train_idx], y.iloc[train_idx]
        Xf_imp = Xf.fillna(Xf.median())
        sc = StandardScaler().fit(Xf_imp)
        Xf_s = sc.transform(Xf_imp)
        sel = SelectKBest(f_classif, k=k).fit(Xf_s, yf)
        counts += sel.get_support().astype(int)
        total += 1
    return (counts / total).sort_values(ascending=False)


def plot_fs_stability(stability, k, show=True):
    d = stability.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["seagreen" if v >= 0.9 else "steelblue" if v >= 0.5 else "lightcoral"
              for v in d.values]
    ax.barh(d.index, d.values, color=colors)
    ax.axvline(0.9, color="green", ls="--", alpha=0.6, label="≥ 90% (stable)")
    ax.axvline(0.5, color="orange", ls="--", alpha=0.6, label="≥ 50% (moderate)")
    ax.set_xlabel(f"Selection frequency across 25 CV folds (k = {k})")
    ax.set_title(f"Feature selection stability (k = {k})")
    ax.set_xlim(0, 1.05)
    ax.legend()
    fig.tight_layout()
    _finish(fig, "10_fs_stability", show)


# ---- B.9 statistical tests ----------------------------------------------
def stats_tests(cv_folds, best_per_model, metric="f1"):
    keys = list(zip(best_per_model["model"], best_per_model["strategy"],
                    best_per_model["k_features"]))
    mat = {}
    for m, s, k in keys:
        sub = cv_folds[(cv_folds["model"] == m) &
                       (cv_folds["strategy"] == s) &
                       (cv_folds["k_features"] == k)] \
            .sort_values("fold")[metric].to_numpy()
        mat[m] = sub
    df_mat = pd.DataFrame(mat)
    friedman = stats.friedmanchisquare(*[df_mat[c] for c in df_mat.columns])

    best = best_per_model.iloc[0]["model"]
    rows = []
    for m in df_mat.columns:
        if m == best:
            continue
        diff = df_mat[best] - df_mat[m]
        p = np.nan if np.allclose(diff, 0) else \
            stats.wilcoxon(df_mat[best], df_mat[m]).pvalue
        rows.append({"best": best, "versus": m,
                     f"mean_diff_{metric}": diff.mean(), "p_value": p})
    pair = pd.DataFrame(rows)
    pv = pair["p_value"].fillna(1.0).to_numpy()
    order = np.argsort(pv)
    adj = np.empty_like(pv)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(pv) - rank) * pv[i])
        adj[i] = min(1.0, running)
    pair["p_holm"] = adj
    return {"friedman_stat": float(friedman.statistic),
            "friedman_p": float(friedman.pvalue),
            "pairwise": pair.round(4), "best_model": best}


# ---- B.9b figures --------------------------------------------------------
def plot_strategy_comparison(summary, show=True):
    real = summary[summary["model"] != "Dummy (baseline)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric in zip(axes, ["f1", "roc_auc"]):
        sns.barplot(data=real, x="model", y=metric, hue="strategy", ax=ax)
        ax.set_title(f"{metric} by model and strategy (avg across k_features)")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _finish(fig, "03_imbalance_strategies", show)


def plot_cv_boxplots(cv_folds, best_per_model,
                     metrics=("f1", "recall", "precision", "roc_auc"),
                     show=True):
    keep = set(zip(best_per_model["model"], best_per_model["strategy"],
                   best_per_model["k_features"]))
    keep.add(("Dummy (baseline)", "none", 0))
    d = cv_folds[[(m, s, k) in keep
                  for m, s, k in zip(cv_folds["model"], cv_folds["strategy"],
                                     cv_folds["k_features"])]]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for ax, metric in zip(axes.flatten(), metrics):
        sns.boxplot(data=d, x="model", y=metric, ax=ax)
        ax.set_title(f"{metric} over the CV folds")
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("")
    fig.tight_layout()
    _finish(fig, "04_cv_boxplots", show)


def plot_metrics_heatmap(best_per_model, show=True):
    d = best_per_model.set_index("model")[METRIC_ORDER]
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.heatmap(d, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Mean CV metrics of all finalist models (best strategy & k each)")
    fig.tight_layout()
    _finish(fig, "05_metrics_heatmap", show)


def oof_probabilities(pipe, X, y, random_state=RANDOM_STATE):
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True,
                         random_state=random_state)
    return cross_val_predict(clone(pipe), X, y, cv=cv,
                             method="predict_proba")[:, 1]


def plot_oof_curves(X_train, y_train, best_per_model, imputer_name,
                    top_n=5, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for _, r in best_per_model.head(top_n).iterrows():
        pipe = build_pipeline(r["model"], r["strategy"], imputer_name,
                              k_features=r["k_features"])
        p = oof_probabilities(pipe, X_train, y_train)
        fpr, tpr, _ = roc_curve(y_train, p)
        axes[0].plot(fpr, tpr,
                     label=f"{r['model']} (AUC={roc_auc_score(y_train, p):.2f})")
        pr, rc, _ = precision_recall_curve(y_train, p)
        axes[1].plot(rc, pr,
                     label=f"{r['model']} (AP={average_precision_score(y_train, p):.2f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate",
                title="ROC curves (out-of-fold, training set) — top 5")
    axes[1].axhline(y_train.mean(), color="k", ls="--", alpha=0.5,
                    label="Prevalence")
    axes[1].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall curves (out-of-fold) — top 5")
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _finish(fig, "06_oof_roc_pr", show)


# ---- B.10 tuning + nested CV --------------------------------------------
def tune_models(X_train, y_train, top_models, imputer_name, n_jobs=1,
                verbose=True):
    tuned = {}
    for _, r in top_models.iterrows():
        pipe = build_pipeline(r["model"], r["strategy"], imputer_name,
                              k_features=r["k_features"])
        gs = GridSearchCV(pipe, PARAM_GRIDS[r["model"]], scoring="f1",
                          cv=make_cv(2), n_jobs=n_jobs, refit=True)
        gs.fit(X_train, y_train)
        tuned[r["model"]] = {"search": gs, "strategy": r["strategy"],
                             "k_features": r["k_features"],
                             "best_params": gs.best_params_,
                             "best_cv_f1": float(gs.best_score_)}
        if verbose:
            print(f"  {r['model']:<18s} (k={r['k_features']}) "
                  f"best CV F1 = {gs.best_score_:.3f} | {gs.best_params_}")
    return tuned


def nested_cv(X_train, y_train, top_models, imputer_name, n_jobs=1,
              verbose=True, outer_repeats=NESTED_OUTER_REPEATS):
    rows = []
    outer = make_cv(outer_repeats, random_state=RANDOM_STATE + 1)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for _, r in top_models.iterrows():
        pipe = build_pipeline(r["model"], r["strategy"], imputer_name,
                              k_features=r["k_features"])
        gs = GridSearchCV(pipe, PARAM_GRIDS[r["model"]], scoring="f1",
                          cv=inner, n_jobs=1)
        res = cross_validate(gs, X_train, y_train, cv=outer, scoring=SCORING,
                             n_jobs=n_jobs, error_score=np.nan)
        row = {"model": r["model"], "strategy": r["strategy"],
               "k_features": r["k_features"]}
        for metric in METRIC_ORDER:
            row[metric] = float(np.nanmean(res[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.nanstd(res[f"test_{metric}"]))
        rows.append(row)
        if verbose:
            print(f"  {r['model']:<18s} (k={r['k_features']}) "
                  f"nested F1 = {row['f1']:.3f} +/- {row['f1_std']:.3f} | "
                  f"AUC = {row['roc_auc']:.3f}")
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


# ---- B.11 final evaluation ----------------------------------------------
def metrics_at_threshold(y_true, proba, threshold=0.5):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "threshold": threshold,
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
        "mcc": matthews_corrcoef(y_true, pred),
    }


def choose_threshold(y_true, oof_proba, criterion="f1"):
    """OOF-optimized threshold (reported for transparency, NOT deployed)."""
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        m = metrics_at_threshold(y_true, oof_proba, t)
        rows.append({k: m[k] for k in ["threshold", "precision", "recall", "f1"]})
    table = pd.DataFrame(rows).round(3)
    best_t = float(table.loc[table[criterion].idxmax(), "threshold"])
    return best_t, table


def plot_threshold(table, chosen_oof, recommended, show=True):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ["precision", "recall", "f1"]:
        ax.plot(table["threshold"], table[c], marker="o", label=c)
    ax.axvline(chosen_oof, color="orange", ls="--",
               label=f"OOF-opt = {chosen_oof:.2f} (overfit)")
    ax.axvline(recommended, color="k", ls="-", lw=2,
               label=f"Recommended = {recommended:.2f}")
    ax.set(xlabel="Decision threshold", ylabel="Score",
           title="Threshold analysis (OOF, training set)")
    ax.legend()
    fig.tight_layout()
    _finish(fig, "07_threshold", show)


def bootstrap_ci(y_true, proba, threshold=0.5, n_boot=1000,
                 random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    store = {k: [] for k in ["precision", "recall", "f1", "roc_auc",
                             "average_precision"]}
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = metrics_at_threshold(y_true[idx], proba[idx], threshold)
        for k in store:
            store[k].append(m[k])
    return pd.DataFrame({k: {"mean": np.mean(v),
                             "ci_low": np.percentile(v, 2.5),
                             "ci_high": np.percentile(v, 97.5)}
                         for k, v in store.items()}).T.round(3)


def plot_test_results(y_test, proba, threshold, model_name, show=True):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["No recurrence", "Recurrence"],
                yticklabels=["No recurrence", "Recurrence"])
    axes[0].set(xlabel="Predicted", ylabel="True",
                title=f"Confusion matrix (threshold={threshold:.2f})")
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, proba):.2f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].set(xlabel="FPR", ylabel="TPR", title="ROC curve (test)")
    axes[1].legend()
    pr, rc, _ = precision_recall_curve(y_test, proba)
    axes[2].plot(rc, pr, label=f"AP = {average_precision_score(y_test, proba):.2f}")
    axes[2].axhline(np.mean(y_test), color="k", ls="--", alpha=0.5,
                    label="Prevalence")
    axes[2].set(xlabel="Recall", ylabel="Precision",
                title="Precision-Recall (test)")
    axes[2].legend()
    fig.suptitle(f"Final model on the held-out test set: {model_name} "
                 f"(threshold = {threshold:.2f})")
    fig.tight_layout()
    _finish(fig, "08_test_results", show)
    return cm


def feature_importance(pipe, X_test, y_test, n_repeats=30,
                       random_state=RANDOM_STATE):
    r = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                               n_repeats=n_repeats, random_state=random_state)
    return pd.DataFrame({"importance_mean": r.importances_mean,
                         "importance_std": r.importances_std},
                        index=X_test.columns).sort_values("importance_mean",
                                                          ascending=False)


def plot_importance(imp, top=12, show=True):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(d.index, d["importance_mean"], xerr=d["importance_std"],
            color="steelblue")
    ax.set(xlabel="Drop in ROC-AUC when shuffled",
           title="Permutation importance (test set)")
    fig.tight_layout()
    _finish(fig, "09_permutation_importance", show)


# ----  NEW: Multi-split evaluation (10 splits) --------------------------
def multi_split_evaluation(X, y, imputer_name, model_name, strategy,
                            k_features, best_params, n_splits=MULTI_SPLIT_N,
                            threshold=RECOMMENDED_THRESHOLD):
    """
    Evaluate the final model configuration across `n_splits` random stratified
    splits. Measures stability of performance (mean ± std) — critical when the
    test set has only 6 positives.
    """
    rows = []
    for seed in range(RANDOM_STATE, RANDOM_STATE + n_splits):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
        pipe = build_pipeline(model_name, strategy, imputer_name,
                              k_features=k_features)
        # Try to apply tuned hyperparameters (skip if they don't fit)
        if best_params:
            try:
                pipe.set_params(**best_params)
            except ValueError:
                pass
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        m = metrics_at_threshold(yte, proba, threshold)
        m["seed"] = seed
        m["n_test_pos"] = int(yte.sum())
        rows.append(m)
    return pd.DataFrame(rows)


def summarize_multi_split(df):
    cols = [c for c in ["accuracy", "balanced_accuracy", "precision",
                        "recall", "f1", "roc_auc", "average_precision", "mcc"]
            if c in df.columns]
    return df[cols].agg(["mean", "std", "min", "max"]).round(3)


def plot_multi_split(df, show=True):
    metrics = ["f1", "recall", "precision", "roc_auc"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flatten(), metrics):
        vals = df[metric].values
        colors = ["steelblue" if v >= df[metric].mean() else "lightcoral"
                  for v in vals]
        ax.bar(range(len(vals)), vals, color=colors, alpha=0.85)
        ax.axhline(df[metric].mean(), color="red", ls="--",
                   label=f"mean = {df[metric].mean():.3f} ± {df[metric].std():.3f}")
        ax.set_xlabel("Split seed index")
        ax.set_ylabel(metric)
        ax.set_title(f"{metric} across {len(df)} random stratified splits")
        ax.legend()
    fig.suptitle(f"Multi-split stability evaluation ({len(df)} splits)",
                 fontsize=13)
    fig.tight_layout()
    _finish(fig, "11_multi_split", show)


# ---- B.12 save + MLflow --------------------------------------------------
def save_table(df, name, index=True):
    _ensure_dirs()
    df.to_csv(OUTPUT_DIR / f"{name}.csv", index=index)


def save_artifacts(state):
    _ensure_dirs()
    imputer_name = state["imputer_name"]
    prep = ImbPipeline([("scaler", StandardScaler()),
                        ("imputer", make_imputer(imputer_name))])
    Xtr = pd.DataFrame(prep.fit_transform(state["X_train"]),
                       columns=state["X_train"].columns,
                       index=state["X_train"].index)
    Xte = pd.DataFrame(prep.transform(state["X_test"]),
                       columns=state["X_test"].columns,
                       index=state["X_test"].index)
    Xtr.assign(target=state["y_train"]).to_csv(
        OUTPUT_DIR / "train_prepared.csv", index=False)
    Xte.assign(target=state["y_test"]).to_csv(
        OUTPUT_DIR / "test_prepared.csv", index=False)
    joblib.dump(prep, OUTPUT_DIR / "preprocessing_pipeline.pkl")

    for name in ["imputer_summary", "cv_summary", "best_per_model",
                 "fs_comparison", "nested_cv", "threshold_table",
                 "importance", "multi_split", "multi_split_summary"]:
        if name in state and isinstance(state[name], pd.DataFrame):
            save_table(state[name], name)

    if "fs_stability" in state:
        save_table(state["fs_stability"].to_frame("frequency"), "fs_stability")

    joblib.dump({
        "model": state["final_model"],
        "feature_names": list(state["X_train"].columns),
        "target_mode": TARGET_MODE, "horizon_months": HORIZON,
        "imputer": imputer_name,
        "threshold_recommended": RECOMMENDED_THRESHOLD,
        "threshold_oof_optimized": state["threshold_oof"],
        "best_model_name": state["best_model_name"],
        "best_params": state["best_params"],
        "best_k_features": state["best_k_features"],
    }, MODEL_DIR / "wpbc_recurrence_model.joblib")

    with open(OUTPUT_DIR / "final_test_metrics.json", "w",
              encoding="utf-8") as f:
        json.dump({
            "best_model": state["best_model_name"],
            "best_params": {k: str(v) for k, v in state["best_params"].items()},
            "best_k_features": state["best_k_features"],
            "imputer": imputer_name,
            "threshold_recommended": RECOMMENDED_THRESHOLD,
            "threshold_oof_optimized": state["threshold_oof"],
            "test_metrics_at_recommended_threshold": state["test_metrics_05"],
            "test_metrics_at_oof_threshold": state["test_metrics_oof"],
            "confusion_matrix_at_recommended": state["confusion_matrix"].tolist(),
            "multi_split_summary": state["multi_split_summary"].to_dict()
                if "multi_split_summary" in state else {},
        }, f, indent=4, default=float)


def log_to_mlflow(state, tracking_uri=MLFLOW_URI,
                  experiment=MLFLOW_EXPERIMENT):
    try:
        import mlflow
    except ImportError:
        print("mlflow not installed: tracking skipped")
        return
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="WPBC_BO5_final") as run:
        mlflow.log_param("dataset", "WPBC")
        mlflow.log_param("target_mode", TARGET_MODE)
        mlflow.log_param("horizon_months", HORIZON)
        mlflow.log_param("n_train", len(state["X_train"]))
        mlflow.log_param("n_test", len(state["X_test"]))
        mlflow.log_param("n_features", state["X_train"].shape[1])
        mlflow.log_param("imputer", state["imputer_name"])
        mlflow.log_param("cv",
                         f"RepeatedStratifiedKFold {CV_SPLITS}x"
                         f"{state.get('cv_repeats', CV_REPEATS)}")
        mlflow.log_param("best_model", state["best_model_name"])
        mlflow.log_param("imbalance_strategy", state["best_strategy"])
        mlflow.log_param("best_k_features", state["best_k_features"])
        mlflow.log_param("threshold_recommended", RECOMMENDED_THRESHOLD)
        mlflow.log_param("threshold_oof_optimized", state["threshold_oof"])
        for k, v in state["best_params"].items():
            mlflow.log_param(f"best_{k}", str(v))
        # Log BOTH thresholds
        for k, v in state["test_metrics_05"].items():
            if k != "threshold":
                mlflow.log_metric(f"test_{k}_thr050", float(v))
        for k, v in state["test_metrics_oof"].items():
            if k != "threshold":
                mlflow.log_metric(f"test_{k}_thrOOF", float(v))
        # Multi-split stability metrics
        if "multi_split_summary" in state:
            mms = state["multi_split_summary"]
            for metric in ["f1", "recall", "roc_auc", "precision"]:
                if metric in mms.columns:
                    mlflow.log_metric(f"multisplit_{metric}_mean",
                                      float(mms.loc["mean", metric]))
                    mlflow.log_metric(f"multisplit_{metric}_std",
                                      float(mms.loc["std", metric]))
        # Nested runs for each candidate
        for _, r in state["best_per_model"].iterrows():
            with mlflow.start_run(
                run_name=f"cv_{r['model']}_k{r['k_features']}_{r['strategy']}",
                nested=True,
            ):
                mlflow.log_param("model", r["model"])
                mlflow.log_param("strategy", r["strategy"])
                mlflow.log_param("k_features", r["k_features"])
                for m in METRIC_ORDER:
                    mlflow.log_metric(f"cv_{m}", float(r[m]))
                    mlflow.log_metric(f"cv_{m}_std", float(r[f"{m}_std"]))
        # Log all artifacts
        for folder in (OUTPUT_DIR, FIG_DIR):
            if folder.exists():
                for f in sorted(folder.iterdir()):
                    if f.is_file():
                        mlflow.log_artifact(str(f))
        model_file = MODEL_DIR / "wpbc_recurrence_model.joblib"
        if model_file.exists():
            mlflow.log_artifact(str(model_file))
        mlflow.set_tag("objective", "BO5 recurrence risk")
        mlflow.set_tag("dataset", "WPBC")
        mlflow.set_tag("threshold_policy", "0.50 recommended (OOF opt overfits)")
        print("MLflow run id:", run.info.run_id)


# ---- B.13 orchestration --------------------------------------------------
def run_pipeline(data_path=None, fast=False, use_mlflow=USE_MLFLOW,
                 show=False, fast_fs=False):
    _ensure_dirs()
    n_rep = 2 if fast else CV_REPEATS
    n_imp = 8 if fast else IMPUTE_REPEATS
    fs_options = FEATURE_SELECTION_OPTIONS_FAST if fast_fs \
        else FEATURE_SELECTION_OPTIONS
    state = {"cv_repeats": n_rep}

    _banner("STEP 1-3  LOAD, TARGET, FEATURES")
    df = load_wpbc(data_path)
    print("Loaded:", df.shape)
    print(horizon_sensitivity(df).to_string(index=False))
    df_model, y = build_target(df)
    X = get_features(df_model)
    print(f"Target mode={TARGET_MODE}, horizon={HORIZON}: {len(X)} patients, "
          f"{int(y.sum())} positives ({100 * y.mean():.1f}%)")
    print("Predictors:", X.shape[1])

    _banner("STEP 4  STRATIFIED SPLIT")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("Train:", X_train.shape, "positives:", int(y_train.sum()))
    print("Test :", X_test.shape, "positives:", int(y_test.sum()))
    state.update(X=X, y=y, X_train=X_train, X_test=X_test,
                 y_train=y_train, y_test=y_test)

    _banner("STEP 5  QUALITY CHECKS AND OUTLIERS (KEPT)")
    print(json.dumps(quality_report(X_train, y_train), indent=2, default=str))
    plot_outliers(X_train, show=show)

    _banner("STEP 6  MISSING VALUES: COMPARE IMPUTERS")
    raw = evaluate_imputers(X_train, n_repeats=n_imp)
    imp_summary = summarize_imputers(raw)
    print(imp_summary.to_string())
    imputer_name = choose_imputer(imp_summary)
    print("\n>>> Chosen imputer:", imputer_name)
    plot_imputer_comparison(imp_summary, show=show)
    state.update(imputer_summary=imp_summary, imputer_name=imputer_name)

    _banner(f"STEP 7-8  CV GRID: 11 MODELS (10 + Voting) x STRATEGIES x "
            f"FEATURE SELECTION {fs_options}")
    cv_folds = run_cv_grid(X_train, y_train, imputer_name,
                           n_repeats=n_rep,
                           feature_selection_options=fs_options)
    cv_summary = summarize_cv(cv_folds)
    best_per_model = rank_models(select_best_config(cv_summary))

    print("\n>>> Best config per model (11 finalists):")
    print(best_per_model[
        ["model", "strategy", "k_features", "f1", "recall", "precision",
         "roc_auc", "average_precision", "final_rank_score"]
    ].round(3).to_string(index=False))

    fs_comp = fs_comparison(cv_summary)
    print("\n>>> Feature selection comparison (averaged across models):")
    print(fs_comp.to_string())
    plot_fs_comparison(cv_summary, show=show)

    plot_strategy_comparison(cv_summary, show=show)
    plot_cv_boxplots(cv_folds, best_per_model, show=show)
    plot_metrics_heatmap(best_per_model, show=show)
    plot_oof_curves(X_train, y_train, best_per_model, imputer_name, show=show)

    state.update(cv_folds=cv_folds, cv_summary=cv_summary,
                 best_per_model=best_per_model, fs_comparison=fs_comp)

    _banner("STEP 9  STATISTICAL TESTS")
    tests = stats_tests(cv_folds, best_per_model)
    print(f"Friedman: stat={tests['friedman_stat']:.3f}, "
          f"p={tests['friedman_p']:.4f}")
    print(tests["pairwise"].to_string(index=False))
    state["tests"] = tests

    _banner("STEP 10  TUNING + NESTED CV (top models)")
    top = best_per_model.head(TUNE_TOP_K)
    tuned = tune_models(X_train, y_train, top, imputer_name)
    nested = nested_cv(X_train, y_train, top, imputer_name,
                       outer_repeats=1 if fast else NESTED_OUTER_REPEATS)

    best_name = nested.iloc[0]["model"]
    best_strategy = tuned[best_name]["strategy"]
    best_k = tuned[best_name]["k_features"]
    print(f"\n>>> Final model: {best_name} | strategy: {best_strategy} | "
          f"k_features: {best_k}")
    state.update(tuned=tuned, nested_cv=nested, best_model_name=best_name,
                 best_strategy=best_strategy, best_k_features=best_k,
                 best_params=tuned[best_name]["best_params"])

    _banner("STEP 11  FINAL EVALUATION ON THE TEST SET")
    final_model = tuned[best_name]["search"].best_estimator_
    oof = oof_probabilities(final_model, X_train, y_train)
    thr_oof, thr_table = choose_threshold(y_train, oof)
    print(f"\n>>> OOF-optimized threshold = {thr_oof:.2f}  "
          f"(reported for transparency, NOT deployed)")
    print(f">>> Recommended threshold   = {RECOMMENDED_THRESHOLD:.2f}  "
          f"(used for all downstream artifacts)")
    plot_threshold(thr_table, thr_oof, RECOMMENDED_THRESHOLD, show=show)

    proba = final_model.predict_proba(X_test)[:, 1]
    m050 = metrics_at_threshold(y_test, proba, RECOMMENDED_THRESHOLD)
    moof = metrics_at_threshold(y_test, proba, thr_oof)
    print("\nTest metrics @ RECOMMENDED threshold 0.50:",
          {k: round(v, 3) for k, v in m050.items()})
    print(f"Test metrics @ OOF-optimized threshold {thr_oof:.2f}:",
          {k: round(v, 3) for k, v in moof.items()})

    cm = plot_test_results(y_test, proba, RECOMMENDED_THRESHOLD,
                           best_name, show=show)
    print("\nClassification report @ recommended 0.50:")
    print(classification_report(y_test,
                                (proba >= RECOMMENDED_THRESHOLD).astype(int),
                                target_names=["No recurrence", "Recurrence"],
                                zero_division=0))
    ci = bootstrap_ci(y_test, proba, RECOMMENDED_THRESHOLD)
    print("Bootstrap 95% CI @ recommended 0.50:\n", ci.to_string())
    imp = feature_importance(final_model, X_test, y_test)
    plot_importance(imp, show=show)
    print("Top features:\n", imp.head(8).round(4).to_string())

    state.update(
        final_model=final_model,
        threshold_oof=thr_oof,
        threshold_recommended=RECOMMENDED_THRESHOLD,
        threshold_table=thr_table,
        test_metrics_05=m050,
        test_metrics_oof=moof,
        confusion_matrix=cm,
        bootstrap_ci=ci,
        importance=imp,
        test_proba=proba,
    )

    # ----  STEP 11b: MULTI-SPLIT STABILITY (10 random splits) -----------
    _banner(f"STEP 11b  MULTI-SPLIT STABILITY ({MULTI_SPLIT_N} splits)")
    df_multi = multi_split_evaluation(
        X, y, imputer_name, best_name, best_strategy, best_k,
        best_params=state["best_params"],
        n_splits=MULTI_SPLIT_N,
        threshold=RECOMMENDED_THRESHOLD,
    )
    multi_summary = summarize_multi_split(df_multi)
    print("Multi-split stability across 10 random splits:")
    print(multi_summary.to_string())
    print("\nPer-split results:")
    print(df_multi[["seed", "f1", "recall", "precision",
                    "roc_auc", "n_test_pos"]].round(3).to_string(index=False))
    plot_multi_split(df_multi, show=show)
    state.update(multi_split=df_multi, multi_split_summary=multi_summary)

    # ----  STEP 11c: FEATURE SELECTION STABILITY -----------------------
    k_for_stability = best_k if best_k > 0 else 12
    _banner(f"STEP 11c  FEATURE SELECTION STABILITY (k = {k_for_stability})")
    if best_k == 0:
        print(f"Note: final model has k=0 (no selection). "
              f"Showing stability for k={k_for_stability} instead.")
    stability = feature_selection_stability(
        X_train, y_train, k=k_for_stability,
        n_repeats=max(2, n_rep), n_splits=CV_SPLITS,
        random_state=RANDOM_STATE,
    )
    print(f"\nTop 15 features by selection frequency (k = {k_for_stability}):")
    print(stability.head(15).round(3).to_string())
    n_stable = int((stability >= 0.9).sum())
    n_moderate = int(((stability >= 0.5) & (stability < 0.9)).sum())
    n_unstable = int((stability < 0.5).sum())
    print(f"\nStable (>=90%): {n_stable} | Moderate (50-90%): {n_moderate} | "
          f"Unstable (<50%): {n_unstable}")
    plot_fs_stability(stability, k_for_stability, show=show)
    state["fs_stability"] = stability
    state["fs_stability_k"] = k_for_stability

    _banner("STEP 12  SAVE + MLFLOW")
    save_artifacts(state)
    if use_mlflow:
        log_to_mlflow(state)
    print("\nWPBC PIPELINE FINISHED.")
    print(" -", OUTPUT_DIR)
    print(" -", FIG_DIR)
    print(" -", MODEL_DIR / "wpbc_recurrence_model.joblib")
    return state





# ==========================================================================
# PART C — ISPY2 PIPELINE
# ==========================================================================

ISPY2_DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    PROJECT_ROOT / "data" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    Path.cwd() / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
]

ISPY2_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ispy2"
ISPY2_FIG_DIR = PROJECT_ROOT / "reports" / "figures_ispy2"
ISPY2_MODEL_DIR = PROJECT_ROOT / "models"


def find_ispy2_data_path(path=None):
    if path is not None:
        candidate = Path(path)
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"ISPY2 dataset not found: {candidate}")

    for candidate in ISPY2_DATA_CANDIDATES:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "ISPY2 CSV not found. Place "
        "'ISPY2-Imaging-Cohort-1-Clinical-Data.csv' in data/raw "
        "or pass --ispy2-data with its full path."
    )


def _ispy2_target(series):
    values = series.astype(str).str.strip().str.lower()

    mapping = {
        "1": 1, "1.0": 1, "yes": 1, "true": 1, "pcr": 1,
        "0": 0, "0.0": 0, "no": 0, "false": 0, "non-pcr": 0,
    }

    target = values.map(mapping)

    if target.isna().any():
        unknown = sorted(values[target.isna()].unique().tolist())
        raise ValueError(f"Unexpected values in pCR target: {unknown}")

    return target.astype(int)


def _ispy2_make_preprocessor(X):
    categorical = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric = [c for c in X.columns if c not in categorical]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformer = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ], sparse_threshold=0.0)

    return transformer, numeric, categorical


def run_ispy2_pipeline(data_path=None, fast=False, use_mlflow=True):
    """
    ISPY2 clinical classification: predict pCR from baseline clinical fields.

    Patient_ID and Arm are excluded to avoid identifier leakage and
    potential treatment-assignment leakage.
    """

    import mlflow

    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        precision_score,
        recall_score,
        f1_score,
        fbeta_score,
        roc_auc_score,
        average_precision_score,
        matthews_corrcoef,
        confusion_matrix,
        classification_report,
        make_scorer,
    )

    output_dir = ISPY2_OUTPUT_DIR
    fig_dir = ISPY2_FIG_DIR
    model_dir = ISPY2_MODEL_DIR

    for folder in (output_dir, fig_dir, model_dir):
        folder.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------------------------

    path = find_ispy2_data_path(data_path)
    df = pd.read_csv(path)

    if "pCR" not in df.columns:
        raise ValueError("Missing required ISPY2 column: pCR")

    if len(df) < 30:
        raise ValueError(f"ISPY2 dataset is unexpectedly small: {df.shape}")

    df = df.dropna(subset=["pCR"]).copy()

    y = _ispy2_target(df["pCR"])

    excluded = [
        c for c in ["Patient_ID", "Arm", "pCR"]
        if c in df.columns
    ]

    X = df.drop(columns=excluded).copy()

    categorical_fields = [
        "HR", "HER2", "MP", "Race",
        "menopausal_status", "ethnicity"
    ]

    for col in categorical_fields:
        if col in X.columns:
            values = X[col].astype(object)
            X[col] = values.where(pd.notna(values), np.nan)

    for col in X.select_dtypes(
        include=["object", "category"]
    ).columns:

        values = X[col].astype(object)

        values = values.replace({
            "": np.nan,
            " ": np.nan,
            "NA": np.nan,
            "N/A": np.nan,
            "nan": np.nan,
            "None": np.nan,
        })

        X[col] = values.where(pd.notna(values), np.nan)

    if X.shape[1] == 0:
        raise ValueError("No predictor columns remain.")

    if y.nunique() != 2:
        raise ValueError(
            f"pCR must contain two classes: {y.value_counts().to_dict()}"
        )

    print("\n" + "=" * 70)
    print("RUNNING ISPY2 PIPELINE — pCR CLASSIFICATION")
    print("=" * 70)

    print("Dataset:", path)
    print("Shape:", df.shape)
    print("Predictors:", list(X.columns))
    print("Excluded columns:", excluded)
    print("Class distribution:")
    print(
        y.value_counts().sort_index().rename(
            index={0: "No pCR", 1: "pCR"}
        )
    )
    print("Missing values:", int(X.isna().sum().sum()))

    # ------------------------------------------------------------------
    # 2. TRAIN / TEST SPLIT
    # ------------------------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor, numeric_cols, categorical_cols = (
        _ispy2_make_preprocessor(X_train)
    )

    # ------------------------------------------------------------------
    # 3. DEFINE MODELS
    # ------------------------------------------------------------------

    model_specs = {
        "LogisticRegression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=42,
        ),

        "KNN": KNeighborsClassifier(
            n_neighbors=5,
            weights="distance",
        ),

        "SVM_RBF": SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),

        "DecisionTree": DecisionTreeClassifier(
            class_weight="balanced",
            min_samples_leaf=3,
            random_state=42,
        ),

        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced_subsample",
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        ),

        "ANN_MLP": MLPClassifier(
            hidden_layer_sizes=(32, 16),
            max_iter=2000,
            early_stopping=True,
            random_state=42,
        ),
    }

    # ------------------------------------------------------------------
    # 4. CROSS-VALIDATION MODEL COMPARISON
    # ------------------------------------------------------------------

    cv_splits = 3 if fast else 5
    cv_repeats = 1 if fast else 3

    cv = RepeatedStratifiedKFold(
        n_splits=cv_splits,
        n_repeats=cv_repeats,
        random_state=42,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
        "balanced_accuracy": "balanced_accuracy",
    }

    rows = []

    print("\nCROSS-VALIDATION")

    for name, estimator in model_specs.items():

        pipe = Pipeline([
            ("preprocessor", clone(preprocessor)),
            ("classifier", clone(estimator)),
        ])

        result = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
        )

        row = {"model": name}

        for metric in scoring:
            values = result[f"test_{metric}"]
            row[metric] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values))

        rows.append(row)

        print(
            f"{name:<22} "
            f"F1={row['f1']:.3f} "
            f"Recall={row['recall']:.3f} "
            f"AUC={row['roc_auc']:.3f} "
            f"AP={row['average_precision']:.3f}"
        )

    cv_results = pd.DataFrame(rows).sort_values(
        ["f1", "average_precision", "roc_auc"],
        ascending=False,
    ).reset_index(drop=True)

    best_name = cv_results.iloc[0]["model"]

    print("\nBEST MODEL:", best_name)

    # ------------------------------------------------------------------
    # 5. SELECTED MODEL
    # ------------------------------------------------------------------

    final_model = Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(model_specs[best_name])),
    ])

    # ------------------------------------------------------------------
    # 6. OOF PROBABILITIES — TRAINING DATA ONLY
    # ------------------------------------------------------------------

    threshold_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=123,
    )

    oof_probabilities = cross_val_predict(
        clone(final_model),
        X_train,
        y_train,
        cv=threshold_cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    # ------------------------------------------------------------------
    # 7. THRESHOLD OPTIMIZATION
    # Objective: maximize MCC while monitoring both classes.
    # The test set is NOT used for threshold selection.
    # ------------------------------------------------------------------

    threshold_rows = []

    for threshold in np.arange(0.05, 0.96, 0.01):

        oof_pred = (
            oof_probabilities >= threshold
        ).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_train,
            oof_pred,
            labels=[0, 1],
        ).ravel()

        specificity = (
            tn / (tn + fp) if (tn + fp) > 0 else 0.0
        )

        threshold_rows.append({
            "threshold": float(round(threshold, 2)),

            "precision": precision_score(
                y_train, oof_pred, zero_division=0
            ),

            "recall": recall_score(
                y_train, oof_pred, zero_division=0
            ),

            "specificity": specificity,

            "f1": f1_score(
                y_train, oof_pred, zero_division=0
            ),

            "f2": fbeta_score(
                y_train, oof_pred, beta=2, zero_division=0
            ),

            "balanced_accuracy": balanced_accuracy_score(
                y_train, oof_pred
            ),

            "mcc": matthews_corrcoef(
                y_train, oof_pred
            ),
        })

    threshold_table = pd.DataFrame(threshold_rows)

    # Select threshold with the highest MCC.
    # In case of a tie, prefer the threshold with higher specificity.
    best_mcc = threshold_table["mcc"].max()

    candidates = threshold_table[
        np.isclose(threshold_table["mcc"], best_mcc)
    ].copy()

    candidates = candidates.sort_values(
        ["specificity", "balanced_accuracy", "threshold"],
        ascending=False,
    )

    decision_threshold = float(
        candidates.iloc[0]["threshold"]
    )

    threshold_table["selected"] = np.isclose(
        threshold_table["threshold"],
        decision_threshold,
    )

    print("\nTHRESHOLD OPTIMIZATION")
    print("Criterion: Maximum MCC")
    print(f"Selected threshold: {decision_threshold:.2f}")

    print("\nSelected threshold metrics:")
    print(
        threshold_table[
            threshold_table["selected"]
        ].to_string(index=False)
    )

    # ------------------------------------------------------------------
    # 8. FINAL MODEL TRAINING AND TEST EVALUATION
    # ------------------------------------------------------------------

    final_model.fit(X_train, y_train)

    probabilities = final_model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= decision_threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    ).ravel()

    test_specificity = (
        tn / (tn + fp) if (tn + fp) > 0 else 0.0
    )

    metrics = {
        "threshold": decision_threshold,

        "accuracy": accuracy_score(
            y_test, predictions
        ),

        "balanced_accuracy": balanced_accuracy_score(
            y_test, predictions
        ),

        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),

        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),

        "specificity": test_specificity,

        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),

        "f2": fbeta_score(
            y_test, predictions, beta=2, zero_division=0
        ),

        "roc_auc": roc_auc_score(
            y_test, probabilities
        ),

        "average_precision": average_precision_score(
            y_test, probabilities
        ),

        "mcc": matthews_corrcoef(
            y_test, predictions
        ),
    }

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1],
    )

    print("\nBEST MODEL:", best_name)
    print(
        "OOF threshold selected on training data "
        f"(MCC criterion): {decision_threshold:.2f}"
    )

    print("\nTEST METRICS:")

    for metric, value in metrics.items():
        print(f"{metric:<22}: {value:.4f}")

    print("\nConfusion matrix:")
    print(cm)

    print("\nClassification report:")

    print(
        classification_report(
            y_test,
            predictions,
            target_names=["No pCR", "pCR"],
            zero_division=0,
        )
    )

    # ------------------------------------------------------------------
    # 9. SAVE RESULTS
    # ------------------------------------------------------------------

    cv_results.to_csv(
        output_dir / "cv_model_comparison.csv",
        index=False,
    )

    threshold_table.to_csv(
        output_dir / "oof_threshold_analysis.csv",
        index=False,
    )

    pd.DataFrame([metrics]).to_csv(
        output_dir / "test_metrics.csv",
        index=False,
    )

    with open(
        output_dir / "classification_report.txt",
        "w",
        encoding="utf-8",
    ) as f:

        f.write(
            classification_report(
                y_test,
                predictions,
                target_names=["No pCR", "pCR"],
                zero_division=0,
            )
        )

        f.write("\nConfusion matrix:\n")
        f.write(np.array2string(cm))

    model_path = model_dir / "ispy2_pcr_model.joblib"

    joblib.dump({
        "model": final_model,
        "feature_names": list(X.columns),
        "target_mapping": {
            "No pCR": 0,
            "pCR": 1,
        },
        "excluded_columns": excluded,
        "threshold": decision_threshold,
        "best_model": best_name,
    }, model_path)

    # ------------------------------------------------------------------
    # 10. MODEL COMPARISON FIGURE
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    plot_data = cv_results.sort_values("f1", ascending=True)

    ax.barh(
        plot_data["model"],
        plot_data["f1"],
    )

    ax.set_xlabel("Mean cross-validation F1-score")
    ax.set_title("ISPY2 model comparison — pCR")

    fig.tight_layout()

    fig.savefig(
        fig_dir / "01_model_comparison_f1.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ------------------------------------------------------------------
    # 11. CONFUSION MATRIX FIGURE
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(5, 4))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["No pCR", "pCR"],
        yticklabels=["No pCR", "pCR"],
        ax=ax,
    )

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("ISPY2 confusion matrix")

    fig.tight_layout()

    fig.savefig(
        fig_dir / "02_confusion_matrix.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ------------------------------------------------------------------
    # 12. THRESHOLD ANALYSIS FIGURE
    # ------------------------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.plot(
        threshold_table["threshold"],
        threshold_table["precision"],
        label="Precision",
    )

    ax.plot(
        threshold_table["threshold"],
        threshold_table["recall"],
        label="Recall",
    )

    ax.plot(
        threshold_table["threshold"],
        threshold_table["specificity"],
        label="Specificity",
    )

    ax.plot(
        threshold_table["threshold"],
        threshold_table["mcc"],
        label="MCC",
    )

    ax.axvline(
        decision_threshold,
        linestyle="--",
        label=f"Selected threshold = {decision_threshold:.2f}",
    )

    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_title("ISPY2 — Threshold analysis")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()

    fig.savefig(
        fig_dir / "03_threshold_analysis.png",
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(fig)

    # ------------------------------------------------------------------
    # 13. MLFLOW TRACKING
    # ------------------------------------------------------------------

    if use_mlflow:

        mlflow.set_tracking_uri("sqlite:///mlflow.db")

        mlflow.set_experiment(
            "ISPY2_pCR_Classification"
        )

        with mlflow.start_run(
            run_name=f"ISPY2_{best_name}"
        ) as run:

            mlflow.log_param("dataset", "ISPY2")
            mlflow.log_param("target", "pCR")
            mlflow.log_param("best_model", best_name)
            mlflow.log_param("test_size", 0.20)

            mlflow.log_param(
                "cv",
                f"RepeatedStratifiedKFold_{cv_splits}x{cv_repeats}",
            )

            mlflow.log_param(
                "threshold_selection",
                "Maximum MCC on OOF training predictions",
            )

            mlflow.log_param(
                "threshold",
                decision_threshold,
            )

            mlflow.log_param(
                "excluded_columns",
                ",".join(excluded),
            )

            mlflow.log_param(
                "numeric_features",
                ",".join(numeric_cols),
            )

            mlflow.log_param(
                "categorical_features",
                ",".join(categorical_cols),
            )

            for metric, value in metrics.items():
                mlflow.log_metric(
                    f"test_{metric}",
                    float(value),
                )

            for _, row in cv_results.iterrows():

                with mlflow.start_run(
                    run_name=f"CV_{row['model']}",
                    nested=True,
                ):

                    mlflow.log_param(
                        "model",
                        row["model"],
                    )

                    for metric in scoring:

                        mlflow.log_metric(
                            f"cv_{metric}",
                            float(row[metric]),
                        )

                        mlflow.log_metric(
                            f"cv_{metric}_std",
                            float(row[f"{metric}_std"]),
                        )

            for artifact in [
                output_dir / "cv_model_comparison.csv",
                output_dir / "oof_threshold_analysis.csv",
                output_dir / "test_metrics.csv",
                output_dir / "classification_report.txt",
                fig_dir / "01_model_comparison_f1.png",
                fig_dir / "02_confusion_matrix.png",
                fig_dir / "03_threshold_analysis.png",
                model_path,
            ]:

                mlflow.log_artifact(str(artifact))

            mlflow.set_tag(
                "target_definition",
                "pCR clinical response",
            )

            mlflow.set_tag(
                "arm_excluded",
                "true",
            )

            print(
                "\nISPY2 MLflow run id:",
                run.info.run_id,
            )

    # ------------------------------------------------------------------
    # 14. FINAL RETURN
    # ------------------------------------------------------------------

    print("\nISPY2 PIPELINE FINISHED")
    print("Results:", output_dir)
    print("Figures:", fig_dir)
    print("Model:", model_path)

    return {
        "best_model": best_name,
        "cv_results": cv_results,
        "test_metrics": metrics,
        "threshold": decision_threshold,
        "threshold_table": threshold_table,
        "confusion_matrix": cm,
        "model": final_model,
    }
