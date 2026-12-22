"""
==========================================================================
 pipeline_wdbc_wpbc.py  (v8.2)
 Unified pipeline: WDBC + WPBC + ISPY2 (6 models, XGBoost balanced) + Notebook

 CHANGELOG v8.2 (ISPY2 only — WDBC/WPBC unchanged):
   - XGBoost: scale_pos_weight=2.1 applied (balanced, F1 up)
   - XGBoost: supports class_weight (translated to scale_pos_weight)
   - Voting: XGBoost inside uses scale_pos_weight=2.1
   - Pandas4Warning suppressed
   - ISPY2 CV grid: 17 configs (was 16)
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingRegressor,
    RandomForestClassifier, RandomForestRegressor, VotingClassifier,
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
from sklearn.preprocessing import (
    LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler,
)
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    XGBClassifier = None

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)
# v8.2: suppress pandas 2.2+ Pandas4Warning
warnings.filterwarnings("ignore", message=".*select_dtypes.*")
warnings.filterwarnings("ignore", message=".*Pandas4Warning.*")
warnings.filterwarnings("ignore", message=".*'str' dtypes.*")
try:
    from pandas.errors import Pandas4Warning
    warnings.filterwarnings("ignore", category=Pandas4Warning)
except ImportError:
    pass

sns.set_theme(style="whitegrid")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ==========================================================================
# PART A — WDBC PIPELINE (UNCHANGED)
# ==========================================================================

def run_wdbc_pipeline():
    """WDBC — Taguchi L9 + ANN. Logic IDENTICAL to v8.1."""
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
        raise ValueError(f"Unexpected shape: {df.shape}")
    if df.isnull().values.any():
        raise ValueError("Missing values found.")

    df = df.drop(columns=["ID"])
    df["diagnosis"] = df["diagnosis"].map({"B": 0, "M": 1})
    X = df.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="raise")
    y = df["diagnosis"].astype(int)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, train_size=TRAIN_RATIO, random_state=RANDOM_STATE, stratify=y)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=TEST_RATIO/(VAL_RATIO+TEST_RATIO),
        random_state=RANDOM_STATE, stratify=y_temp)

    scaler_pipeline = Pipeline([("scaler", MinMaxScaler(feature_range=(-1, 1)))])
    X_train_s = scaler_pipeline.fit_transform(X_train)
    X_val_s = scaler_pipeline.transform(X_val)
    X_test_s = scaler_pipeline.transform(X_test)

    def to_df(feat, tgt):
        r = pd.DataFrame(feat, columns=X.columns)
        r["diagnosis"] = tgt.to_numpy()
        return r
    to_df(X_train_s, y_train).to_csv(OUTPUT_DIR / "train.csv", index=False)
    to_df(X_val_s, y_val).to_csv(OUTPUT_DIR / "validation.csv", index=False)
    to_df(X_test_s, y_test).to_csv(OUTPUT_DIR / "test.csv", index=False)
    joblib.dump(scaler_pipeline, OUTPUT_DIR / "preprocessing_pipeline.pkl")

    L9 = [[0,0,0,0],[0,1,1,1],[0,2,2,2],
          [1,0,1,2],[1,1,2,0],[1,2,0,1],
          [2,0,2,1],[2,1,0,2],[2,2,1,0]]
    factor_names = list(TAGUCHI_LEVELS.keys())
    taguchi_trials = []
    for i, row in enumerate(L9, start=1):
        cfg = {factor_names[j]: TAGUCHI_LEVELS[factor_names[j]][row[j]]
               for j in range(len(factor_names))}
        cfg["trial"] = i
        taguchi_trials.append(cfg)

    taguchi_results = []
    print("\n========== TAGUCHI OPTIMIZATION ==========")
    for cfg in taguchi_trials:
        accs = []
        for seed in REPEATS:
            ann = MLPClassifier(
                hidden_layer_sizes=(cfg["hidden_neurons"],),
                activation=cfg["activation"], solver="adam",
                learning_rate_init=cfg["learning_rate_init"],
                alpha=cfg["alpha"], max_iter=1500,
                early_stopping=False, random_state=seed)
            ann.fit(X_train_s, y_train)
            accs.append(accuracy_score(y_val, ann.predict(X_val_s)))
        v = np.maximum(np.array(accs), 1e-10)
        sn = -10 * np.log10(np.mean(1.0/(v**2)))
        taguchi_results.append({**cfg,
            "mean_validation_accuracy": float(np.mean(accs)),
            "std_validation_accuracy": float(np.std(accs)),
            "sn_ratio": float(sn)})
    pd.DataFrame(taguchi_results).to_csv(OUTPUT_DIR / "taguchi_results.csv", index=False)
    best_result = max(taguchi_results, key=lambda x: x["sn_ratio"])
    best_config = {k: best_result[k] for k in factor_names}

    X_tv = np.vstack([X_train_s, X_val_s])
    y_tv = pd.concat([y_train, y_val], ignore_index=True)
    final_ann = MLPClassifier(
        hidden_layer_sizes=(best_config["hidden_neurons"],),
        activation=best_config["activation"], solver="adam",
        learning_rate_init=best_config["learning_rate_init"],
        alpha=best_config["alpha"], max_iter=1500,
        early_stopping=False, random_state=RANDOM_STATE)
    final_ann.fit(X_tv, y_tv)

    pred = final_ann.predict(X_test_s)
    proba = final_ann.predict_proba(X_test_s)[:, 1]
    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred, zero_division=0)
    auc = roc_auc_score(y_test, proba)
    cm = confusion_matrix(y_test, pred)

    print(f"\nWDBC FINAL: Acc={acc:.4f} | F1={f1:.4f} | AUC={auc:.4f}")
    joblib.dump({"scaler": scaler_pipeline, "model": final_ann,
                 "feature_names": list(X.columns),
                 "target_mapping": {"B": 0, "M": 1},
                 "best_taguchi_config": best_config},
                MODEL_DIR / "wdbc_taguchi_ann.joblib")
    with open(OUTPUT_DIR / "final_test_metrics.json", "w") as f:
        json.dump({"accuracy": acc, "f1_score": f1, "roc_auc": auc,
                   "confusion_matrix": cm.tolist(),
                   "best_taguchi_config": best_config}, f, indent=4)

    with mlflow.start_run(run_name="WDBC_Taguchi_ANN_Final"):
        mlflow.log_param("dataset", "WDBC")
        for k, v in best_config.items():
            mlflow.log_param(f"best_{k}", v)
        mlflow.log_metric("test_accuracy", acc)
        mlflow.log_metric("test_f1", f1)
        mlflow.log_metric("test_roc_auc", auc)

    return {"best_config": best_config, "test_accuracy": acc,
            "test_f1": f1, "test_auc": auc}


# ==========================================================================
# PART B — WPBC PIPELINE (UNCHANGED — 6 models)
# ==========================================================================

DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "breast+cancer+wisconsin+prognostic" / "wpbc.data",
    PROJECT_ROOT / "data" / "raw" / "wpbc.data",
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
MULTI_SPLIT_N = 10

IMPUTER_CANDIDATES = ["mean", "median", "knn_k3", "knn_k5", "knn_k7",
                      "knn_k10", "tree_d3", "tree_d5", "forest"]
IMPUTE_TEST_COLUMNS = ["lymph_node_status", "tumor_size"]
IMPUTE_MASK_FRAC = 0.15
IMPUTE_REPEATS = 30
FEATURE_SELECTION_OPTIONS = [0, 8, 12, 16, 20]
FEATURE_SELECTION_OPTIONS_FAST = [0, 12]
STRATEGIES = ["none", "class_weight", "smote"]
SELECTION_METRICS = ["f1", "roc_auc", "average_precision", "recall"]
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
METRIC_ORDER = list(SCORING.keys())


def _ensure_dirs():
    for d in (OUTPUT_DIR, FIG_DIR, MODEL_DIR):
        d.mkdir(parents=True, exist_ok=True)


def _finish(fig, name, show):
    _ensure_dirs()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)


def _banner(text):
    print("\n" + "=" * 70 + f"\n {text}\n" + "=" * 70)


def find_data_path(path=None):
    if path is not None: return Path(path)
    if os.environ.get("WPBC_PATH"): return Path(os.environ["WPBC_PATH"])
    for c in DATA_CANDIDATES:
        if c.exists(): return c
    raise FileNotFoundError("wpbc.data not found. Searched:\n  "
                            + "\n  ".join(str(c) for c in DATA_CANDIDATES))


def load_wpbc(path=None, check_integrity=True):
    df = pd.read_csv(find_data_path(path), header=None, names=WPBC_COLUMNS, na_values="?")
    if check_integrity:
        assert df.shape == (198, 35)
        assert df["outcome"].value_counts().to_dict() == {"N": 151, "R": 47}
    return df


def horizon_sensitivity(df, horizons=(12, 24, 36, 48, 60)):
    rows = []
    for h in horizons:
        pos = int(((df["outcome"] == "R") & (df["time"] <= h)).sum())
        neg = int((df["time"] > h).sum())
        cens = int(((df["outcome"] == "N") & (df["time"] <= h)).sum())
        rows.append({"horizon": h, "positive": pos, "negative": neg,
                     "censored": cens, "usable": pos+neg,
                     "% positive": round(100*pos/max(pos+neg, 1), 1)})
    return pd.DataFrame(rows)


def build_target(df, mode=TARGET_MODE, horizon=HORIZON):
    d = df.copy()
    def label(row):
        if row["time"] > horizon: return 0
        if row["outcome"] == "R": return 1
        return np.nan
    d["target"] = d.apply(label, axis=1)
    d = d.dropna(subset=["target"]).copy()
    d["target"] = d["target"].astype(int)
    return d.reset_index(drop=True), d["target"].reset_index(drop=True)


LEAKAGE_COLUMNS = ["ID", "outcome", "time", "target"]


def get_features(df_model):
    return df_model.drop(columns=[c for c in LEAKAGE_COLUMNS if c in df_model.columns])


def split_data(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size,
                            stratify=y, random_state=random_state)


def quality_report(X, y):
    miss = X.isna().sum()
    return {"n_samples": len(X), "n_features": X.shape[1],
            "n_missing_total": int(miss.sum()),
            "missing_by_column": miss[miss > 0].to_dict(),
            "n_duplicated_rows": int(X.duplicated().sum()),
            "class_counts": y.value_counts().sort_index().to_dict(),
            "positive_rate_%": round(100 * float(y.mean()), 1)}


def outlier_report(X, k=1.5):
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    n_out = ((X < low) | (X > high)).sum()
    return pd.DataFrame({"n_outliers": n_out,
                         "% outliers": (100*n_out/len(X)).round(1),
                         "skewness": X.skew().round(2)}).sort_values("n_outliers", ascending=False)


def plot_outliers(X, top=12, show=True):
    rep = outlier_report(X).head(top)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(x=rep["n_outliers"], y=rep.index, color="steelblue", ax=ax)
    ax.set_title("IQR outliers (kept)")
    fig.tight_layout()
    _finish(fig, "01_outliers_kept", show)


def make_imputer(name, random_state=RANDOM_STATE):
    if name in ("mean", "median"): return SimpleImputer(strategy=name)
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
        try: pvals[name] = stats.wilcoxon(pivot[name], pivot[baseline]).pvalue
        except ValueError: pvals[name] = np.nan
    out[f"p_vs_{baseline}"] = pd.Series(pvals)
    return out.sort_values("nrmse_mean").round(4)


BASELINE_IMPUTERS = ("mean", "median")


def choose_imputer(summary, model_based_only=True):
    pool = summary.drop(index=list(BASELINE_IMPUTERS), errors="ignore") \
        if model_based_only else summary
    return pool["nrmse_mean"].idxmin()


def plot_imputer_comparison(summary, show=True):
    s = summary.sort_values("nrmse_mean")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = ["seagreen" if i == 0 else "steelblue" for i in range(len(s))]
    ax.barh(s.index[::-1], s["nrmse_mean"][::-1], xerr=s["nrmse_std"][::-1],
            color=colors[::-1], alpha=0.9)
    ax.set_xlabel("NRMSE (lower is better)")
    ax.set_title("Imputation benchmark")
    fig.tight_layout()
    _finish(fig, "02_imputer_comparison", show)


MODEL_SPECS = {
    "LogisticRegression": (LogisticRegression, dict(max_iter=5000), True),
    "SVM_RBF": (SVC, dict(kernel="rbf", probability=True), True),
    "ExtraTrees": (ExtraTreesClassifier, dict(n_estimators=200, n_jobs=1), True),
    "GaussianNB": (GaussianNB, dict(), False),
    "KNN": (KNeighborsClassifier, dict(n_neighbors=5), False),
    "Voting": (None, dict(), "special"),
}

PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "SVM_RBF": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
    "ExtraTrees": {"clf__max_depth": [None, 3, 5, 10],
                   "clf__min_samples_leaf": [1, 3, 5],
                   "clf__max_features": ["sqrt", 0.3]},
    "GaussianNB": {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
    "KNN": {"clf__n_neighbors": [3, 5, 7, 10, 15], "clf__weights": ["uniform", "distance"]},
    "Voting": {"clf__weights": [None, [1, 1, 1], [2, 1, 2], [1, 1, 2]]},
}


def _get_strategies_for(model_name):
    _, _, supports_cw = MODEL_SPECS[model_name]
    if supports_cw == "special": return ["none", "smote"]
    if supports_cw: return STRATEGIES
    return [s for s in STRATEGIES if s != "class_weight"]


def build_voting_pipeline(strategy="none", imputer_name="median",
                          k_features=0, random_state=RANDOM_STATE):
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
        ], voting="soft")))
    return ImbPipeline(steps)


def build_pipeline(model_name, strategy="none", imputer_name="median",
                   k_features=0, random_state=RANDOM_STATE, dummy=False):
    if model_name == "Voting":
        return build_voting_pipeline(strategy, imputer_name, k_features, random_state)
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


def make_cv(n_repeats=CV_REPEATS, n_splits=CV_SPLITS, random_state=RANDOM_STATE):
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
                                 scoring=SCORING, n_jobs=n_jobs, error_score=np.nan)
            for fold in range(len(res["test_f1"])):
                row = {"model": model_name, "strategy": strategy,
                       "k_features": k, "fold": fold}
                for metric in METRIC_ORDER:
                    row[metric] = res[f"test_{metric}"][fold]
                rows.append(row)
            if verbose:
                k_str = "all" if k == 0 else str(k)
                print(f"  [{i:3d}/{total}] {model_name:<18s} | {strategy:<12s} | "
                      f"k={k_str:<4s} | F1={np.nanmean(res['test_f1']):.3f}  "
                      f"AUC={np.nanmean(res['test_roc_auc']):.3f}  "
                      f"({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows)


def summarize_cv(cv_folds, metrics=SELECTION_METRICS):
    g = cv_folds.groupby(["model", "strategy", "k_features"])[METRIC_ORDER]
    summ = g.mean().copy()
    for m in METRIC_ORDER:
        summ[f"{m}_std"] = g.std()[m]
    real = summ[summ.index.get_level_values("model") != "Dummy (baseline)"].copy()
    real["rank_score"] = real[metrics].rank(ascending=False, method="average").mean(axis=1)
    summ["rank_score"] = real["rank_score"]
    return summ.reset_index().sort_values(["rank_score"], na_position="last")


def select_best_config(summary):
    real = summary[summary["model"] != "Dummy (baseline)"]
    idx = real.groupby("model")["rank_score"].idxmin()
    return real.loc[idx].sort_values("rank_score").reset_index(drop=True)


def rank_models(bpm, metrics=SELECTION_METRICS):
    d = bpm.copy()
    d["final_rank_score"] = d[metrics].rank(ascending=False).mean(axis=1)
    return d.sort_values("final_rank_score").reset_index(drop=True)


def fs_comparison(summary):
    real = summary[summary["model"] != "Dummy (baseline)"]
    best_per_mfs = real.loc[real.groupby(["model", "k_features"])["rank_score"].idxmin()]
    return best_per_mfs.groupby("k_features").agg(
        n_models=("model", "count"), mean_rank_score=("rank_score", "mean"),
        mean_f1=("f1", "mean"), mean_roc_auc=("roc_auc", "mean"),
        mean_recall=("recall", "mean"),
        mean_average_precision=("average_precision", "mean")
    ).sort_values("mean_rank_score").round(3)


def plot_fs_comparison(summary, show=True):
    real = summary[summary["model"] != "Dummy (baseline)"]
    best_per_mfs = real.loc[real.groupby(["model", "k_features"])["rank_score"].idxmin()]
    pivot = best_per_mfs.pivot(index="model", columns="k_features", values="f1")
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(pivot, annot=True, fmt=".3f", cmap="YlGnBu", ax=ax)
    ax.set_title("Best F1 per model × k_features")
    fig.tight_layout()
    _finish(fig, "03b_fs_comparison", show)


def feature_selection_stability(X, y, k=12, n_repeats=CV_REPEATS,
                                 n_splits=CV_SPLITS, random_state=RANDOM_STATE):
    cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                  random_state=random_state)
    counts = pd.Series(0, index=X.columns, dtype=int)
    total = 0
    for train_idx, _ in cv.split(X, y):
        Xf, yf = X.iloc[train_idx], y.iloc[train_idx]
        Xf_imp = Xf.fillna(Xf.median())
        sc = StandardScaler().fit(Xf_imp)
        sel = SelectKBest(f_classif, k=k).fit(sc.transform(Xf_imp), yf)
        counts += sel.get_support().astype(int)
        total += 1
    return (counts / total).sort_values(ascending=False)


def plot_fs_stability(stability, k, show=True):
    d = stability.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["seagreen" if v >= 0.9 else "steelblue" if v >= 0.5 else "lightcoral"
              for v in d.values]
    ax.barh(d.index, d.values, color=colors)
    ax.set_xlabel(f"Selection frequency (k = {k})")
    ax.set_title(f"FS stability (k = {k})")
    ax.set_xlim(0, 1.05)
    fig.tight_layout()
    _finish(fig, "10_fs_stability", show)


def stats_tests(cv_folds, bpm, metric="f1"):
    keys = list(zip(bpm["model"], bpm["strategy"], bpm["k_features"]))
    mat = {}
    for m, s, k in keys:
        sub = cv_folds[(cv_folds["model"] == m) & (cv_folds["strategy"] == s) &
                       (cv_folds["k_features"] == k)].sort_values("fold")[metric].to_numpy()
        mat[m] = sub
    df_mat = pd.DataFrame(mat)
    fr = stats.friedmanchisquare(*[df_mat[c] for c in df_mat.columns])
    best = bpm.iloc[0]["model"]
    rows = []
    for m in df_mat.columns:
        if m == best: continue
        diff = df_mat[best] - df_mat[m]
        p = np.nan if np.allclose(diff, 0) else stats.wilcoxon(df_mat[best], df_mat[m]).pvalue
        rows.append({"best": best, "versus": m,
                     f"mean_diff_{metric}": diff.mean(), "p_value": p})
    pair = pd.DataFrame(rows)
    pv = pair["p_value"].fillna(1.0).to_numpy()
    order = np.argsort(pv); adj = np.empty_like(pv); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(pv) - r) * pv[i])
        adj[i] = min(1.0, run)
    pair["p_holm"] = adj
    return {"friedman_stat": float(fr.statistic), "friedman_p": float(fr.pvalue),
            "pairwise": pair.round(4), "best_model": best}


def plot_strategy_comparison(summary, show=True):
    real = summary[summary["model"] != "Dummy (baseline)"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, metric in zip(axes, ["f1", "roc_auc"]):
        sns.barplot(data=real, x="model", y=metric, hue="strategy", ax=ax)
        ax.set_title(f"{metric} by model and strategy")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _finish(fig, "03_imbalance_strategies", show)


def plot_cv_boxplots(cv_folds, bpm, show=True):
    keep = set(zip(bpm["model"], bpm["strategy"], bpm["k_features"]))
    keep.add(("Dummy (baseline)", "none", 0))
    d = cv_folds[[(m, s, k) in keep for m, s, k in
                  zip(cv_folds["model"], cv_folds["strategy"], cv_folds["k_features"])]]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for ax, metric in zip(axes.flatten(), ["f1", "recall", "precision", "roc_auc"]):
        sns.boxplot(data=d, x="model", y=metric, ax=ax)
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("")
    fig.tight_layout()
    _finish(fig, "04_cv_boxplots", show)


def plot_metrics_heatmap(bpm, show=True):
    d = bpm.set_index("model")[METRIC_ORDER]
    fig, ax = plt.subplots(figsize=(11, 5))
    sns.heatmap(d, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Mean CV metrics")
    fig.tight_layout()
    _finish(fig, "05_metrics_heatmap", show)


def oof_probabilities(pipe, X, y, random_state=RANDOM_STATE):
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=random_state)
    return cross_val_predict(clone(pipe), X, y, cv=cv, method="predict_proba")[:, 1]


def plot_oof_curves(X_train, y_train, bpm, imputer_name, top_n=5, show=True):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for _, r in bpm.head(top_n).iterrows():
        pipe = build_pipeline(r["model"], r["strategy"], imputer_name,
                              k_features=r["k_features"])
        p = oof_probabilities(pipe, X_train, y_train)
        fpr, tpr, _ = roc_curve(y_train, p)
        axes[0].plot(fpr, tpr, label=f"{r['model']} (AUC={roc_auc_score(y_train, p):.2f})")
        pr, rc, _ = precision_recall_curve(y_train, p)
        axes[1].plot(rc, pr, label=f"{r['model']} (AP={average_precision_score(y_train, p):.2f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].legend(fontsize=8)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    _finish(fig, "06_oof_roc_pr", show)


def tune_models(X_train, y_train, top_models, imputer_name, n_jobs=1, verbose=True):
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
    return tuned


def nested_cv(X_train, y_train, top_models, imputer_name, n_jobs=1, verbose=True,
              outer_repeats=NESTED_OUTER_REPEATS):
    rows = []
    outer = make_cv(outer_repeats, random_state=RANDOM_STATE + 1)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    for _, r in top_models.iterrows():
        pipe = build_pipeline(r["model"], r["strategy"], imputer_name,
                              k_features=r["k_features"])
        gs = GridSearchCV(pipe, PARAM_GRIDS[r["model"]], scoring="f1", cv=inner, n_jobs=1)
        res = cross_validate(gs, X_train, y_train, cv=outer, scoring=SCORING,
                             n_jobs=n_jobs, error_score=np.nan)
        row = {"model": r["model"], "strategy": r["strategy"], "k_features": r["k_features"]}
        for metric in METRIC_ORDER:
            row[metric] = float(np.nanmean(res[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.nanstd(res[f"test_{metric}"]))
        rows.append(row)
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def metrics_at_threshold(y_true, proba, threshold=0.5):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"threshold": threshold, "accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "average_precision": average_precision_score(y_true, proba),
            "mcc": matthews_corrcoef(y_true, pred)}


def choose_threshold(y_true, oof_proba, criterion="f1"):
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        m = metrics_at_threshold(y_true, oof_proba, t)
        rows.append({k: m[k] for k in ["threshold", "precision", "recall", "f1"]})
    table = pd.DataFrame(rows).round(3)
    return float(table.loc[table[criterion].idxmax(), "threshold"]), table


def plot_threshold(table, chosen_oof, recommended, show=True):
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in ["precision", "recall", "f1"]:
        ax.plot(table["threshold"], table[c], marker="o", label=c)
    ax.axvline(chosen_oof, color="orange", ls="--", label=f"OOF = {chosen_oof:.2f}")
    ax.axvline(recommended, color="k", ls="-", lw=2, label=f"Rec = {recommended:.2f}")
    ax.legend()
    fig.tight_layout()
    _finish(fig, "07_threshold", show)


def bootstrap_ci(y_true, proba, threshold=0.5, n_boot=1000, random_state=RANDOM_STATE):
    rng = np.random.RandomState(random_state)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    store = {k: [] for k in ["precision", "recall", "f1", "roc_auc", "average_precision"]}
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        m = metrics_at_threshold(y_true[idx], proba[idx], threshold)
        for k in store: store[k].append(m[k])
    return pd.DataFrame({k: {"mean": np.mean(v), "ci_low": np.percentile(v, 2.5),
                              "ci_high": np.percentile(v, 97.5)}
                          for k, v in store.items()}).T.round(3)


def plot_test_results(y_test, proba, threshold, model_name, show=True):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["No rec", "Rec"], yticklabels=["No rec", "Rec"])
    axes[0].set_title(f"CM (threshold={threshold:.2f})")
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, proba):.2f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].legend()
    pr, rc, _ = precision_recall_curve(y_test, proba)
    axes[2].plot(rc, pr, label=f"AP={average_precision_score(y_test, proba):.2f}")
    axes[2].axhline(np.mean(y_test), color="k", ls="--", alpha=0.5)
    axes[2].legend()
    fig.suptitle(f"Final test: {model_name}")
    fig.tight_layout()
    _finish(fig, "08_test_results", show)
    return cm


def feature_importance(pipe, X_test, y_test, n_repeats=30, random_state=RANDOM_STATE):
    r = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                               n_repeats=n_repeats, random_state=random_state)
    return pd.DataFrame({"importance_mean": r.importances_mean,
                         "importance_std": r.importances_std},
                        index=X_test.columns).sort_values("importance_mean", ascending=False)


def plot_importance(imp, top=12, show=True):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(d.index, d["importance_mean"], xerr=d["importance_std"], color="steelblue")
    ax.set_title("Permutation importance")
    fig.tight_layout()
    _finish(fig, "09_permutation_importance", show)


def multi_split_evaluation(X, y, imputer_name, model_name, strategy, k_features,
                            best_params, n_splits=MULTI_SPLIT_N,
                            threshold=RECOMMENDED_THRESHOLD):
    rows = []
    for seed in range(RANDOM_STATE, RANDOM_STATE + n_splits):
        Xtr, Xte, ytr, yte = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=seed)
        pipe = build_pipeline(model_name, strategy, imputer_name, k_features=k_features)
        if best_params:
            try: pipe.set_params(**best_params)
            except ValueError: pass
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        m = metrics_at_threshold(yte, proba, threshold)
        m["seed"] = seed; m["n_test_pos"] = int(yte.sum())
        rows.append(m)
    return pd.DataFrame(rows)


def summarize_multi_split(df):
    cols = [c for c in ["accuracy", "balanced_accuracy", "precision", "recall",
                        "f1", "roc_auc", "average_precision", "mcc"] if c in df.columns]
    return df[cols].agg(["mean", "std", "min", "max"]).round(3)


def plot_multi_split(df, show=True):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flatten(), ["f1", "recall", "precision", "roc_auc"]):
        vals = df[metric].values
        colors = ["steelblue" if v >= df[metric].mean() else "lightcoral" for v in vals]
        ax.bar(range(len(vals)), vals, color=colors, alpha=0.85)
        ax.axhline(df[metric].mean(), color="red", ls="--",
                   label=f"mean={df[metric].mean():.3f} ± {df[metric].std():.3f}")
        ax.legend()
    fig.suptitle(f"Multi-split ({len(df)} splits)")
    fig.tight_layout()
    _finish(fig, "11_multi_split", show)


def save_artifacts(state):
    _ensure_dirs()
    imputer_name = state["imputer_name"]
    prep = ImbPipeline([("scaler", StandardScaler()),
                        ("imputer", make_imputer(imputer_name))])
    Xtr = pd.DataFrame(prep.fit_transform(state["X_train"]),
                       columns=state["X_train"].columns, index=state["X_train"].index)
    Xte = pd.DataFrame(prep.transform(state["X_test"]),
                       columns=state["X_test"].columns, index=state["X_test"].index)
    Xtr.assign(target=state["y_train"]).to_csv(OUTPUT_DIR / "train_prepared.csv", index=False)
    Xte.assign(target=state["y_test"]).to_csv(OUTPUT_DIR / "test_prepared.csv", index=False)
    joblib.dump(prep, OUTPUT_DIR / "preprocessing_pipeline.pkl")
    for name in ["imputer_summary", "cv_summary", "best_per_model", "fs_comparison",
                 "nested_cv", "threshold_table", "importance", "multi_split",
                 "multi_split_summary"]:
        if name in state and isinstance(state[name], pd.DataFrame):
            state[name].to_csv(OUTPUT_DIR / f"{name}.csv", index=(name != "cv_summary"))
    if "fs_stability" in state:
        state["fs_stability"].to_frame("frequency").to_csv(OUTPUT_DIR / "fs_stability.csv")
    joblib.dump({
        "model": state["final_model"], "feature_names": list(state["X_train"].columns),
        "target_mode": TARGET_MODE, "horizon_months": HORIZON,
        "imputer": imputer_name, "threshold_recommended": RECOMMENDED_THRESHOLD,
        "threshold_oof_optimized": state["threshold_oof"],
        "best_model_name": state["best_model_name"],
        "best_params": state["best_params"],
        "best_k_features": state["best_k_features"],
    }, MODEL_DIR / "wpbc_recurrence_model.joblib")
    with open(OUTPUT_DIR / "final_test_metrics.json", "w") as f:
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


def log_to_mlflow(state, tracking_uri=MLFLOW_URI, experiment=MLFLOW_EXPERIMENT):
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    with mlflow.start_run(run_name="WPBC_BO5_final"):
        mlflow.log_param("dataset", "WPBC")
        mlflow.log_param("models_count", 6)
        mlflow.log_param("imputer", state["imputer_name"])
        mlflow.log_param("best_model", state["best_model_name"])
        mlflow.log_param("best_strategy", state["best_strategy"])
        mlflow.log_param("best_k_features", state["best_k_features"])
        for k, v in state["test_metrics_05"].items():
            if k != "threshold": mlflow.log_metric(f"test_{k}_thr050", float(v))
        for k, v in state["test_metrics_oof"].items():
            if k != "threshold": mlflow.log_metric(f"test_{k}_thrOOF", float(v))
        for _, r in state["best_per_model"].iterrows():
            with mlflow.start_run(run_name=f"cv_{r['model']}_k{r['k_features']}_{r['strategy']}", nested=True):
                mlflow.log_param("model", r["model"])
                for m in METRIC_ORDER:
                    mlflow.log_metric(f"cv_{m}", float(r[m]))
        for folder in (OUTPUT_DIR, FIG_DIR):
            if folder.exists():
                for f in sorted(folder.iterdir()):
                    if f.is_file(): mlflow.log_artifact(str(f))
        print("MLflow WPBC logged.")


def run_pipeline(data_path=None, fast=False, use_mlflow=USE_MLFLOW,
                 show=False, fast_fs=False):
    _ensure_dirs()
    n_rep = 2 if fast else CV_REPEATS
    n_imp = 8 if fast else IMPUTE_REPEATS
    fs_options = FEATURE_SELECTION_OPTIONS_FAST if fast_fs else FEATURE_SELECTION_OPTIONS
    state = {"cv_repeats": n_rep}

    _banner("WPBC STEP 1-3  LOAD")
    df = load_wpbc(data_path)
    print("Loaded:", df.shape)
    print(horizon_sensitivity(df).to_string(index=False))
    df_model, y = build_target(df)
    X = get_features(df_model)
    print(f"Horizon={HORIZON}: {len(X)} patients, {int(y.sum())} positives")

    _banner("WPBC STEP 4  SPLIT")
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {X_train.shape} pos={int(y_train.sum())} | "
          f"Test: {X_test.shape} pos={int(y_test.sum())}")
    state.update(X=X, y=y, X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test)

    _banner("WPBC STEP 5  QUALITY")
    print(json.dumps(quality_report(X_train, y_train), indent=2, default=str))
    plot_outliers(X_train, show=show)

    _banner("WPBC STEP 6  IMPUTATION")
    raw = evaluate_imputers(X_train, n_repeats=n_imp)
    imp_summary = summarize_imputers(raw)
    imputer_name = choose_imputer(imp_summary)
    print(imp_summary.to_string())
    print(f"\n>>> Chosen imputer: {imputer_name}")
    plot_imputer_comparison(imp_summary, show=show)
    state.update(imputer_summary=imp_summary, imputer_name=imputer_name)

    _banner(f"WPBC STEP 7-8  CV GRID {fs_options}")
    cv_folds = run_cv_grid(X_train, y_train, imputer_name, n_repeats=n_rep,
                           feature_selection_options=fs_options)
    cv_summary = summarize_cv(cv_folds)
    bpm = rank_models(select_best_config(cv_summary))
    print("\n>>> Best config per model:")
    print(bpm[["model", "strategy", "k_features", "f1", "recall", "roc_auc",
               "average_precision", "final_rank_score"]].round(3).to_string(index=False))
    fs_comp = fs_comparison(cv_summary)
    print("\n>>> FS comparison:")
    print(fs_comp.to_string())
    plot_fs_comparison(cv_summary, show=show)
    plot_strategy_comparison(cv_summary, show=show)
    plot_cv_boxplots(cv_folds, bpm, show=show)
    plot_metrics_heatmap(bpm, show=show)
    plot_oof_curves(X_train, y_train, bpm, imputer_name, show=show)
    state.update(cv_folds=cv_folds, cv_summary=cv_summary,
                 best_per_model=bpm, fs_comparison=fs_comp)

    _banner("WPBC STEP 9  STATS TESTS")
    tests = stats_tests(cv_folds, bpm)
    print(f"Friedman: p={tests['friedman_p']:.4f}")
    print(tests["pairwise"].to_string(index=False))
    state["tests"] = tests

    _banner("WPBC STEP 10  TUNING + NESTED CV")
    top = bpm.head(TUNE_TOP_K)
    tuned = tune_models(X_train, y_train, top, imputer_name)
    nested = nested_cv(X_train, y_train, top, imputer_name,
                       outer_repeats=1 if fast else NESTED_OUTER_REPEATS)
    best_name = nested.iloc[0]["model"]
    print(f"\n>>> Final model: {best_name}")
    state.update(tuned=tuned, nested_cv=nested, best_model_name=best_name,
                 best_strategy=tuned[best_name]["strategy"],
                 best_k_features=tuned[best_name]["k_features"],
                 best_params=tuned[best_name]["best_params"])

    _banner("WPBC STEP 11  FINAL EVAL")
    final_model = tuned[best_name]["search"].best_estimator_
    oof = oof_probabilities(final_model, X_train, y_train)
    thr_oof, thr_table = choose_threshold(y_train, oof)
    plot_threshold(thr_table, thr_oof, RECOMMENDED_THRESHOLD, show=show)
    proba = final_model.predict_proba(X_test)[:, 1]
    m050 = metrics_at_threshold(y_test, proba, RECOMMENDED_THRESHOLD)
    moof = metrics_at_threshold(y_test, proba, thr_oof)
    print(f"Test @ 0.50:", {k: round(v, 3) for k, v in m050.items()})
    print(f"Test @ OOF({thr_oof:.2f}):", {k: round(v, 3) for k, v in moof.items()})
    cm = plot_test_results(y_test, proba, RECOMMENDED_THRESHOLD, best_name, show=show)
    ci = bootstrap_ci(y_test, proba, RECOMMENDED_THRESHOLD)
    print("Bootstrap CI:\n", ci.to_string())
    imp = feature_importance(final_model, X_test, y_test)
    plot_importance(imp, show=show)
    state.update(final_model=final_model, threshold_oof=thr_oof,
                 threshold_table=thr_table, test_metrics_05=m050,
                 test_metrics_oof=moof, confusion_matrix=cm, bootstrap_ci=ci,
                 importance=imp, test_proba=proba)

    _banner(f"WPBC STEP 11b  MULTI-SPLIT")
    df_multi = multi_split_evaluation(X, y, imputer_name, best_name,
                                       state["best_strategy"], state["best_k_features"],
                                       state["best_params"], n_splits=MULTI_SPLIT_N)
    multi_summary = summarize_multi_split(df_multi)
    print(multi_summary.to_string())
    plot_multi_split(df_multi, show=show)
    state.update(multi_split=df_multi, multi_split_summary=multi_summary)

    _banner("WPBC STEP 11c  FS STABILITY")
    k_stab = state["best_k_features"] if state["best_k_features"] > 0 else 12
    stability = feature_selection_stability(X_train, y_train, k=k_stab,
                                             n_repeats=max(2, n_rep))
    print(f"Stable (>=90%): {(stability >= 0.9).sum()}")
    plot_fs_stability(stability, k_stab, show=show)
    state["fs_stability"] = stability
    state["fs_stability_k"] = k_stab

    _banner("WPBC STEP 12  SAVE + MLFLOW")
    save_artifacts(state)
    if use_mlflow:
        log_to_mlflow(state)
    print("WPBC PIPELINE FINISHED.")
    return state


# ==========================================================================
# PART C — ISPY2 PIPELINE (v8.2 — XGBoost balanced)
# ==========================================================================

ISPY2_DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    PROJECT_ROOT / "data" / "raw" / "ispy2" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    Path.cwd() / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
]

ISPY2_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ispy2"
ISPY2_FIG_DIR = PROJECT_ROOT / "reports" / "figures_ispy2"
ISPY2_MODEL_DIR = PROJECT_ROOT / "models"
ISPY2_RANDOM_STATE = 42
ISPY2_TEST_SIZE = 0.20
ISPY2_CV_SPLITS = 5
ISPY2_CV_REPEATS = 3
ISPY2_MULTI_SPLIT_N = 10
ISPY2_TUNE_TOP_K = 2
ISPY2_NESTED_OUTER_REPEATS = 2

ISPY2_IMPUTER_CANDIDATES = ["knn_k3", "knn_k5", "knn_k7", "knn_k10",
                             "iter_tree_d3", "iter_tree_d5",
                             "iter_rf", "iter_et", "iter_gb"]
ISPY2_IMPUTE_REPEATS = 20
ISPY2_IMPUTE_MASK_FRAC = 0.15

# v8.2: XGBoost now supports class_weight (translated to scale_pos_weight)
ISPY2_MODEL_SPECS = {
    "LogisticRegression": (LogisticRegression, dict(max_iter=3000), True),
    "SVM_RBF": (SVC, dict(kernel="rbf", probability=True), True),
    "RandomForest": (RandomForestClassifier, dict(n_estimators=300, n_jobs=1,
                                                    min_samples_leaf=2), True),
    "ANN_MLP": (MLPClassifier, dict(hidden_layer_sizes=(32, 16), max_iter=2000,
                                     early_stopping=True), False),
    "Voting": (None, dict(), "special"),
}
if HAS_XGBOOST:
    ISPY2_MODEL_SPECS["XGBoost"] = (XGBClassifier, dict(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        eval_metric="logloss", n_jobs=1, tree_method="hist"), True)
else:
    ISPY2_MODEL_SPECS["ExtraTrees"] = (ExtraTreesClassifier,
                                        dict(n_estimators=300, n_jobs=1,
                                             min_samples_leaf=2), True)

ISPY2_SCALE_POS_WEIGHT = 2.1

ISPY2_STRATEGIES = ["none", "class_weight", "smote"]
ISPY2_SELECTION_METRICS = ["f1", "roc_auc", "average_precision", "recall"]
ISPY2_RECOMMENDED_THRESHOLD = 0.50
ISPY2_SCORING = SCORING
ISPY2_METRIC_ORDER = METRIC_ORDER

ISPY2_PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.01, 0.03, 0.1, 0.3, 1, 3, 10]},
    "SVM_RBF": {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", 0.01, 0.001]},
    "RandomForest": {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 10],
                     "clf__min_samples_leaf": [1, 2, 3]},
    "ANN_MLP": {"clf__hidden_layer_sizes": [(16,), (32, 16), (64, 32)],
                "clf__alpha": [1e-4, 1e-3, 1e-2]},
    "Voting": {"clf__weights": [None, [1, 1, 1], [2, 1, 2], [1, 1, 2]]},
}
if HAS_XGBOOST:
    ISPY2_PARAM_GRIDS["XGBoost"] = {
        "clf__n_estimators": [100, 200], "clf__max_depth": [3, 5, 7],
        "clf__learning_rate": [0.03, 0.1]}
else:
    ISPY2_PARAM_GRIDS["ExtraTrees"] = {
        "clf__n_estimators": [200, 400], "clf__max_depth": [None, 5, 10],
        "clf__min_samples_leaf": [1, 2, 3]}


def find_ispy2_data_path(path=None):
    if path is not None: return Path(path)
    if os.environ.get("ISPY2_PATH"): return Path(os.environ["ISPY2_PATH"])
    for c in ISPY2_DATA_CANDIDATES:
        if c.exists(): return c
    raise FileNotFoundError("ISPY2 CSV not found.")


def _ispy2_target(series):
    values = series.astype(str).str.strip().str.lower()
    mapping = {"1": 1, "1.0": 1, "yes": 1, "true": 1, "pcr": 1,
               "0": 0, "0.0": 0, "no": 0, "false": 0, "non-pcr": 0}
    target = values.map(mapping)
    if target.isna().any():
        raise ValueError(f"Unexpected pCR values: {sorted(values[target.isna()].unique())}")
    return target.astype(int)


def _ispy2_clean(df, include_arm=False):
    df = df.copy()
    if "pCR" not in df.columns: raise ValueError("Missing pCR column")
    df = df.dropna(subset=["pCR"]).copy()
    y = _ispy2_target(df["pCR"])
    excluded = [c for c in ["Patient_ID", "pCR"] if c in df.columns]
    if not include_arm and "Arm" in df.columns:
        excluded.append("Arm")
    X = df.drop(columns=excluded).copy()
    for col in X.select_dtypes(include=["object", "category"]).columns:
        s = X[col].astype(object).replace({"": np.nan, " ": np.nan, "NA": np.nan,
                                            "N/A": np.nan, "nan": np.nan, "None": np.nan})
        if col == "menopausal_status":
            def _simp(v):
                if pd.isna(v): return np.nan
                sv = str(v).lower()
                if sv.startswith("premenopausal"): return "Premenopausal"
                if sv.startswith("postmenopausal"): return "Postmenopausal"
                if sv.startswith("perimenopausal"): return "Perimenopausal"
                return "Other"
            s = s.apply(_simp)
        X[col] = s
    return X.reset_index(drop=True), y.reset_index(drop=True)


def _check_mp_leakage(X, y):
    if "MP" not in X.columns: return None
    mp = pd.to_numeric(X["MP"], errors="coerce")
    valid = mp.notna() & y.notna()
    if valid.sum() < 20: return None
    corr = float(mp[valid].corr(y[valid]))
    if abs(corr) > 0.6:
        print(f"\n[WARNING] MP correlates {corr:.2f} with pCR — "
              f"potential POST-TREATMENT leakage. Verify against ISPY2 data dictionary.")
    return corr


def _make_ispy2_imputer(name):
    if name.startswith("knn_k"):
        return KNNImputer(n_neighbors=int(name.replace("knn_k", "")))
    if name.startswith("iter_tree_d"):
        d = int(name.replace("iter_tree_d", ""))
        return IterativeImputer(
            estimator=DecisionTreeRegressor(max_depth=d, min_samples_leaf=5,
                                            random_state=ISPY2_RANDOM_STATE),
            max_iter=10, initial_strategy="most_frequent",
            random_state=ISPY2_RANDOM_STATE)
    if name == "iter_rf":
        return IterativeImputer(
            estimator=RandomForestRegressor(n_estimators=50, min_samples_leaf=3,
                                            random_state=ISPY2_RANDOM_STATE, n_jobs=1),
            max_iter=3, initial_strategy="most_frequent",
            random_state=ISPY2_RANDOM_STATE)
    if name == "iter_et":
        return IterativeImputer(
            estimator=ExtraTreesRegressor(n_estimators=50, min_samples_leaf=3,
                                          random_state=ISPY2_RANDOM_STATE, n_jobs=1),
            max_iter=3, initial_strategy="most_frequent",
            random_state=ISPY2_RANDOM_STATE)
    if name == "iter_gb":
        return IterativeImputer(
            estimator=GradientBoostingRegressor(n_estimators=50, max_depth=2,
                                                random_state=ISPY2_RANDOM_STATE),
            max_iter=5, initial_strategy="most_frequent",
            random_state=ISPY2_RANDOM_STATE)
    raise ValueError(f"Unknown ISPY2 imputer: {name}")


class ISPY2Preprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, imputer_name="iter_rf"):
        self.imputer_name = imputer_name

    def _identify_types(self, X):
        cats = X.select_dtypes(include=["object", "category"]).columns.tolist()
        nums = [c for c in X.columns if c not in cats]
        return cats, nums

    def _fit_encoders(self, X, cats):
        encoders = {}
        for col in cats:
            le = LabelEncoder()
            vals = X[col].dropna().astype(str).str.strip().unique()
            vals = [v for v in vals if v not in ("", "NA", "None", "nan")]
            le.fit(vals)
            encoders[col] = le
        return encoders

    def _apply_encoders(self, X, encoders, cats, nums):
        parts = []
        for col in cats:
            le = encoders[col]
            def safe(v):
                if pd.isna(v): return np.nan
                sv = str(v).strip()
                if sv in ("", "NA", "None", "nan"): return np.nan
                try: return float(le.transform([sv])[0])
                except ValueError: return np.nan
            parts.append(X[col].apply(safe).to_numpy(dtype=float))
        for col in nums:
            parts.append(pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float))
        return np.column_stack(parts) if parts else np.zeros((len(X), 0))

    def fit(self, X, y=None):
        self.cats_, self.nums_ = self._identify_types(X)
        self.encoders_ = self._fit_encoders(X, self.cats_)
        X_enc = self._apply_encoders(X, self.encoders_, self.cats_, self.nums_)
        self.n_cats_ = len(self.cats_)
        self.n_nums_ = len(self.nums_)
        self.cat_idx_ = list(range(self.n_cats_))
        self.num_idx_ = list(range(self.n_cats_, self.n_cats_ + self.n_nums_))
        self.imputer_ = _make_ispy2_imputer(self.imputer_name)
        self.imputer_.fit(X_enc)
        X_imp = self.imputer_.transform(X_enc)
        for i in self.cat_idx_:
            X_imp[:, i] = np.rint(np.clip(X_imp[:, i], 0, 1000))
        if self.n_cats_ > 0:
            try:
                self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            except TypeError:
                self.onehot_ = OneHotEncoder(handle_unknown="ignore", sparse=False)
            self.onehot_.fit(X_imp[:, self.cat_idx_])
        else:
            self.onehot_ = None
        self.scaler_ = StandardScaler().fit(X_imp[:, self.num_idx_]) if self.n_nums_ > 0 else None
        return self

    def transform(self, X):
        X_enc = self._apply_encoders(X, self.encoders_, self.cats_, self.nums_)
        X_imp = self.imputer_.transform(X_enc)
        for i in self.cat_idx_:
            X_imp[:, i] = np.rint(np.clip(X_imp[:, i], 0, 1000))
        parts = []
        if self.onehot_ is not None:
            parts.append(self.onehot_.transform(X_imp[:, self.cat_idx_]))
        if self.scaler_ is not None:
            parts.append(self.scaler_.transform(X_imp[:, self.num_idx_]))
        return np.hstack(parts) if parts else np.zeros((len(X), 0))


def _ispy2_encode_for_benchmark(X, cats):
    enc_parts = []; cat_idx = []
    for i, col in enumerate(X.columns):
        if col in cats:
            le = LabelEncoder()
            vals = X[col].dropna().astype(str).str.strip().unique()
            vals = [v for v in vals if v not in ("", "NA", "None", "nan")]
            le.fit(vals)
            def safe(v):
                if pd.isna(v): return np.nan
                sv = str(v).strip()
                if sv in ("", "NA", "None", "nan"): return np.nan
                try: return float(le.transform([sv])[0])
                except ValueError: return np.nan
            enc_parts.append(X[col].apply(safe).to_numpy(dtype=float))
            cat_idx.append(i)
        else:
            enc_parts.append(pd.to_numeric(X[col], errors="coerce").to_numpy(dtype=float))
    return np.column_stack(enc_parts), cat_idx


def evaluate_ispy2_imputers(X_encoded, cat_idx, n_repeats=ISPY2_IMPUTE_REPEATS,
                             mask_frac=ISPY2_IMPUTE_MASK_FRAC):
    rng = np.random.RandomState(ISPY2_RANDOM_STATE)
    X_arr = X_encoded.astype(float)
    cat_set = set(cat_idx)
    rows = []
    for col_idx in range(X_arr.shape[1]):
        known = np.flatnonzero(~np.isnan(X_arr[:, col_idx]))
        col_std = np.nanstd(X_arr[:, col_idx])
        if len(known) < 20 or col_std == 0: continue
        n_mask = max(3, int(mask_frac * len(known)))
        masks = [rng.choice(known, n_mask, replace=False) for _ in range(n_repeats)]
        for rep, masked in enumerate(masks):
            X_masked = X_arr.copy()
            truth = X_arr[masked, col_idx].copy()
            X_masked[masked, col_idx] = np.nan
            for imp_name in ISPY2_IMPUTER_CANDIDATES:
                try:
                    imp = _make_ispy2_imputer(imp_name)
                    X_imp = imp.fit_transform(X_masked)
                    pred = X_imp[masked, col_idx]
                    if col_idx in cat_set: pred = np.rint(pred)
                    rmse = float(np.sqrt(np.mean((pred - truth) ** 2)))
                    rows.append({"column": col_idx, "repeat": rep, "imputer": imp_name,
                                 "rmse": rmse, "nrmse": rmse / col_std})
                except Exception:
                    rows.append({"column": col_idx, "repeat": rep, "imputer": imp_name,
                                 "rmse": np.nan, "nrmse": np.nan})
    return pd.DataFrame(rows)


def summarize_ispy2_imputers(raw):
    return raw.groupby("imputer")["nrmse"].agg(
        nrmse_mean="mean", nrmse_std="std").round(4).sort_values("nrmse_mean")


def choose_ispy2_imputer(summary):
    return summary["nrmse_mean"].idxmin()


def build_ispy2_voting_pipeline(strategy="none", imputer_name="iter_rf"):
    """
    v8.2: Voting — LR + RF + XGBoost (all balanced).
    - LR: class_weight='balanced'
    - RF: class_weight='balanced'
    - XGB: scale_pos_weight=2.1 (XGBoost's equivalent of class_weight)
    """
    steps = [("prep", ISPY2Preprocessor(imputer_name=imputer_name))]
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=ISPY2_RANDOM_STATE)))
    estimators = [
        ("lr", LogisticRegression(max_iter=3000, class_weight="balanced",
                                   random_state=ISPY2_RANDOM_STATE)),
        ("rf", RandomForestClassifier(n_estimators=300, n_jobs=1, min_samples_leaf=2,
                                       class_weight="balanced",
                                       random_state=ISPY2_RANDOM_STATE)),
    ]
    if HAS_XGBOOST:
        estimators.append(("xgb", XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.05,
            eval_metric="logloss", n_jobs=1, tree_method="hist",
            scale_pos_weight=ISPY2_SCALE_POS_WEIGHT,
            random_state=ISPY2_RANDOM_STATE)))
    else:
        estimators.append(("et", ExtraTreesClassifier(
            n_estimators=300, n_jobs=1, min_samples_leaf=2,
            class_weight="balanced", random_state=ISPY2_RANDOM_STATE)))
    steps.append(("clf", VotingClassifier(estimators=estimators, voting="soft")))
    return ImbPipeline(steps)


def build_ispy2_pipeline(model_name, strategy="none", imputer_name="iter_rf"):
    """
    v8.2: XGBoost now supports class_weight strategy via scale_pos_weight.
    """
    if model_name == "Voting":
        return build_ispy2_voting_pipeline(strategy, imputer_name)
    steps = [("prep", ISPY2Preprocessor(imputer_name=imputer_name))]
    if strategy == "smote":
        steps.append(("smote", SMOTE(k_neighbors=3, random_state=ISPY2_RANDOM_STATE)))
    cls, params, supports_cw = ISPY2_MODEL_SPECS[model_name]
    params = dict(params)
    if strategy == "class_weight":
        if not supports_cw:
            raise ValueError(f"{model_name} does not support class_weight")
        if model_name == "XGBoost":
            params["scale_pos_weight"] = ISPY2_SCALE_POS_WEIGHT
        else:
            params["class_weight"] = "balanced"
    if "random_state" in cls().get_params():
        params["random_state"] = ISPY2_RANDOM_STATE
    steps.append(("clf", cls(**params)))
    return ImbPipeline(steps)


def _ispy2_strategies_for(model_name):
    _, _, supports_cw = ISPY2_MODEL_SPECS[model_name]
    if supports_cw == "special": return ["none", "smote"]
    if supports_cw: return ISPY2_STRATEGIES
    return [s for s in ISPY2_STRATEGIES if s != "class_weight"]


def make_ispy2_cv(n_repeats=ISPY2_CV_REPEATS):
    return RepeatedStratifiedKFold(n_splits=ISPY2_CV_SPLITS, n_repeats=n_repeats,
                                    random_state=ISPY2_RANDOM_STATE)


def run_ispy2_cv_grid(X_train, y_train, imputer_name, n_repeats=ISPY2_CV_REPEATS,
                       n_jobs=1, verbose=True):
    cv = make_ispy2_cv(n_repeats)
    configs = [("Dummy (baseline)", "none", True)]
    for m in ISPY2_MODEL_SPECS:
        for s in _ispy2_strategies_for(m):
            configs.append((m, s, False))
    rows = []
    for i, (model_name, strategy, dummy) in enumerate(configs, 1):
        t0 = time.time()
        pipe = (ImbPipeline([("prep", ISPY2Preprocessor(imputer_name=imputer_name)),
                             ("clf", DummyClassifier(strategy="prior"))])
                if dummy else build_ispy2_pipeline(model_name, strategy, imputer_name))
        res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=ISPY2_SCORING,
                              n_jobs=n_jobs, error_score=np.nan)
        for fold in range(len(res["test_f1"])):
            row = {"model": model_name, "strategy": strategy, "fold": fold}
            for m in ISPY2_METRIC_ORDER:
                row[m] = res[f"test_{m}"][fold]
            rows.append(row)
        if verbose:
            print(f"  [{i:2d}/{len(configs)}] {model_name:<18s} | {strategy:<12s} | "
                  f"F1={np.nanmean(res['test_f1']):.3f} AUC={np.nanmean(res['test_roc_auc']):.3f} "
                  f"({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows)


def summarize_ispy2_cv(cv_folds):
    g = cv_folds.groupby(["model", "strategy"])[ISPY2_METRIC_ORDER]
    summ = g.mean().copy()
    for m in ISPY2_METRIC_ORDER:
        summ[f"{m}_std"] = g.std()[m]
    real = summ[summ.index.get_level_values("model") != "Dummy (baseline)"].copy()
    real["rank_score"] = real[ISPY2_SELECTION_METRICS].rank(ascending=False).mean(axis=1)
    summ["rank_score"] = real["rank_score"]
    return summ.reset_index().sort_values("rank_score", na_position="last")


def select_best_ispy2_config(summary):
    real = summary[summary["model"] != "Dummy (baseline)"]
    idx = real.groupby("model")["rank_score"].idxmin()
    return real.loc[idx].sort_values("rank_score").reset_index(drop=True)


def rank_ispy2_models(bpm):
    d = bpm.copy()
    d["final_rank_score"] = d[ISPY2_SELECTION_METRICS].rank(ascending=False).mean(axis=1)
    return d.sort_values("final_rank_score").reset_index(drop=True)


def stats_tests_ispy2(cv_folds, bpm, metric="f1"):
    mat = {}
    for _, r in bpm.iterrows():
        sub = cv_folds[(cv_folds["model"] == r["model"]) &
                       (cv_folds["strategy"] == r["strategy"])].sort_values("fold")[metric].to_numpy()
        mat[r["model"]] = sub
    df_mat = pd.DataFrame(mat)
    fr = stats.friedmanchisquare(*[df_mat[c] for c in df_mat.columns])
    best = bpm.iloc[0]["model"]
    rows = []
    for m in df_mat.columns:
        if m == best: continue
        diff = df_mat[best] - df_mat[m]
        p = np.nan if np.allclose(diff, 0) else stats.wilcoxon(df_mat[best], df_mat[m]).pvalue
        rows.append({"best": best, "versus": m, f"mean_diff_{metric}": diff.mean(), "p_value": p})
    pair = pd.DataFrame(rows)
    pv = pair["p_value"].fillna(1.0).to_numpy()
    order = np.argsort(pv); adj = np.empty_like(pv); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(pv) - r) * pv[i]); adj[i] = min(1.0, run)
    pair["p_holm"] = adj
    return {"friedman_stat": float(fr.statistic), "friedman_p": float(fr.pvalue),
            "pairwise": pair.round(4), "best_model": best}


def metrics_at_threshold_ispy2(y_true, proba, threshold=ISPY2_RECOMMENDED_THRESHOLD):
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {"threshold": threshold, "accuracy": accuracy_score(y_true, pred),
            "balanced_accuracy": balanced_accuracy_score(y_true, pred),
            "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred, zero_division=0),
            "f1": f1_score(y_true, pred, zero_division=0),
            "roc_auc": roc_auc_score(y_true, proba),
            "average_precision": average_precision_score(y_true, proba),
            "mcc": matthews_corrcoef(y_true, pred)}


def choose_threshold_ispy2(y_true, oof_proba, criterion="f1"):
    rows = []
    for t in np.arange(0.05, 0.96, 0.05):
        m = metrics_at_threshold_ispy2(y_true, oof_proba, t)
        rows.append({k: m[k] for k in ["threshold", "precision", "recall", "f1"]})
    table = pd.DataFrame(rows).round(3)
    return float(table.loc[table[criterion].idxmax(), "threshold"]), table


def bootstrap_ci_ispy2(y_true, proba, threshold=ISPY2_RECOMMENDED_THRESHOLD, n_boot=1000):
    rng = np.random.RandomState(ISPY2_RANDOM_STATE)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    store = {k: [] for k in ["precision", "recall", "f1", "roc_auc", "average_precision"]}
    for _ in range(n_boot):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        m = metrics_at_threshold_ispy2(y_true[idx], proba[idx], threshold)
        for k in store: store[k].append(m[k])
    return pd.DataFrame({k: {"mean": np.mean(v), "ci_low": np.percentile(v, 2.5),
                              "ci_high": np.percentile(v, 97.5)}
                          for k, v in store.items()}).T.round(3)


def feature_importance_ispy2(pipe, X_test, y_test, n_repeats=30):
    r = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                n_repeats=n_repeats, random_state=ISPY2_RANDOM_STATE)
    return pd.DataFrame({"importance_mean": r.importances_mean,
                         "importance_std": r.importances_std},
                        index=[f"f{i}" for i in range(len(r.importances_mean))]) \
        .sort_values("importance_mean", ascending=False)


def multi_split_ispy2(X, y, imputer_name, model_name, strategy,
                       n_splits=ISPY2_MULTI_SPLIT_N):
    rows = []
    for seed in range(ISPY2_RANDOM_STATE, ISPY2_RANDOM_STATE + n_splits):
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=ISPY2_TEST_SIZE,
                                                stratify=y, random_state=seed)
        pipe = build_ispy2_pipeline(model_name, strategy, imputer_name)
        pipe.fit(Xtr, ytr)
        proba = pipe.predict_proba(Xte)[:, 1]
        m = metrics_at_threshold_ispy2(yte, proba)
        m["seed"] = seed; m["n_test_pos"] = int(yte.sum())
        rows.append(m)
    return pd.DataFrame(rows)


def summarize_multi_split_ispy2(df):
    cols = [c for c in ["accuracy", "balanced_accuracy", "precision", "recall",
                        "f1", "roc_auc", "average_precision", "mcc"] if c in df.columns]
    return df[cols].agg(["mean", "std", "min", "max"]).round(3)


def tune_ispy2_models(X_train, y_train, top_models, imputer_name, n_jobs=1, verbose=True):
    tuned = {}
    for _, r in top_models.iterrows():
        model_name = r["model"]
        if model_name not in ISPY2_PARAM_GRIDS:
            if verbose: print(f"  [SKIP] {model_name}")
            continue
        pipe = build_ispy2_pipeline(model_name, r["strategy"], imputer_name)
        gs = GridSearchCV(pipe, ISPY2_PARAM_GRIDS[model_name], scoring="f1",
                          cv=make_ispy2_cv(2), n_jobs=n_jobs, refit=True)
        gs.fit(X_train, y_train)
        tuned[model_name] = {"search": gs, "strategy": r["strategy"],
                             "best_params": gs.best_params_,
                             "best_cv_f1": float(gs.best_score_)}
        if verbose:
            print(f"  {model_name:<18s} best CV F1 = {gs.best_score_:.3f} | {gs.best_params_}")
    return tuned


def nested_cv_ispy2(X_train, y_train, top_models, imputer_name,
                     n_jobs=1, verbose=True, outer_repeats=ISPY2_NESTED_OUTER_REPEATS):
    rows = []
    outer = make_ispy2_cv(outer_repeats)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=ISPY2_RANDOM_STATE)
    for _, r in top_models.iterrows():
        model_name = r["model"]
        if model_name not in ISPY2_PARAM_GRIDS: continue
        pipe = build_ispy2_pipeline(model_name, r["strategy"], imputer_name)
        gs = GridSearchCV(pipe, ISPY2_PARAM_GRIDS[model_name], scoring="f1", cv=inner, n_jobs=1)
        res = cross_validate(gs, X_train, y_train, cv=outer, scoring=ISPY2_SCORING,
                             n_jobs=n_jobs, error_score=np.nan)
        row = {"model": model_name, "strategy": r["strategy"]}
        for metric in ISPY2_METRIC_ORDER:
            row[metric] = float(np.nanmean(res[f"test_{metric}"]))
            row[f"{metric}_std"] = float(np.nanstd(res[f"test_{metric}"]))
        rows.append(row)
        if verbose:
            print(f"  {model_name:<18s} nested F1 = {row['f1']:.3f} +/- {row['f1_std']:.3f}")
    return pd.DataFrame(rows).sort_values("f1", ascending=False).reset_index(drop=True)


def _finish_ispy2(fig, name, show):
    ISPY2_FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(ISPY2_FIG_DIR / f"{name}.png", dpi=130, bbox_inches="tight")
    if show: plt.show()
    plt.close(fig)


def plot_ispy2_imputers(summary, show=True):
    fig, ax = plt.subplots(figsize=(9, 5))
    s = summary.sort_values("nrmse_mean")
    ax.barh(s.index[::-1], s["nrmse_mean"][::-1], xerr=s["nrmse_std"][::-1],
            color="steelblue", alpha=0.85)
    ax.set_title("ISPY2 — imputation benchmark")
    fig.tight_layout()
    _finish_ispy2(fig, "01_ispy2_imputer_benchmark", show)


def plot_ispy2_strategies(summary, show=True):
    real = summary[summary["model"] != "Dummy (baseline)"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric in zip(axes, ["f1", "roc_auc"]):
        sns.barplot(data=real, x="model", y=metric, hue="strategy", ax=ax)
        ax.set_title(f"ISPY2 {metric}")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    _finish_ispy2(fig, "02_ispy2_strategies", show)


def plot_ispy2_boxplots(cv_folds, bpm, show=True):
    keep = set(zip(bpm["model"], bpm["strategy"]))
    keep.add(("Dummy (baseline)", "none"))
    d = cv_folds[[(m, s) in keep for m, s in zip(cv_folds["model"], cv_folds["strategy"])]]
    fig, axes = plt.subplots(2, 2, figsize=(16, 9))
    for ax, metric in zip(axes.flatten(), ["f1", "recall", "precision", "roc_auc"]):
        sns.boxplot(data=d, x="model", y=metric, ax=ax)
        ax.tick_params(axis="x", rotation=45)
        ax.set_xlabel("")
    fig.tight_layout()
    _finish_ispy2(fig, "03_ispy2_cv_boxplots", show)


def plot_ispy2_heatmap(bpm, show=True):
    d = bpm.set_index("model")[ISPY2_METRIC_ORDER]
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(d, annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("ISPY2 — mean CV metrics")
    fig.tight_layout()
    _finish_ispy2(fig, "04_ispy2_metrics_heatmap", show)


def plot_ispy2_test_results(y_test, proba, threshold, model_name, show=True):
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[0],
                xticklabels=["No pCR", "pCR"], yticklabels=["No pCR", "pCR"])
    axes[0].set_title(f"CM (threshold={threshold:.2f})")
    fpr, tpr, _ = roc_curve(y_test, proba)
    axes[1].plot(fpr, tpr, label=f"AUC={roc_auc_score(y_test, proba):.2f}")
    axes[1].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[1].legend()
    pr, rc, _ = precision_recall_curve(y_test, proba)
    axes[2].plot(rc, pr, label=f"AP={average_precision_score(y_test, proba):.2f}")
    axes[2].axhline(np.mean(y_test), color="k", ls="--", alpha=0.5)
    axes[2].legend()
    fig.suptitle(f"ISPY2 — {model_name}")
    fig.tight_layout()
    _finish_ispy2(fig, "05_ispy2_test_results", show)
    return cm


def plot_ispy2_multi_split(df, show=True):
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, metric in zip(axes.flatten(), ["f1", "recall", "precision", "roc_auc"]):
        vals = df[metric].values
        colors = ["steelblue" if v >= df[metric].mean() else "lightcoral" for v in vals]
        ax.bar(range(len(vals)), vals, color=colors, alpha=0.85)
        ax.axhline(df[metric].mean(), color="red", ls="--",
                   label=f"mean={df[metric].mean():.3f} ± {df[metric].std():.3f}")
        ax.legend()
    fig.suptitle(f"ISPY2 multi-split ({len(df)} splits)")
    fig.tight_layout()
    _finish_ispy2(fig, "06_ispy2_multi_split", show)


def plot_ispy2_threshold(table, chosen_oof, recommended, show=True):
    fig, ax = plt.subplots(figsize=(8, 5))
    for c in ["precision", "recall", "f1"]:
        ax.plot(table["threshold"], table[c], marker="o", label=c)
    ax.axvline(chosen_oof, color="orange", ls="--", label=f"OOF = {chosen_oof:.2f}")
    ax.axvline(recommended, color="k", ls="-", lw=2, label=f"Rec = {recommended:.2f}")
    ax.legend()
    fig.tight_layout()
    _finish_ispy2(fig, "07_ispy2_threshold", show)


def run_ispy2_pipeline(data_path=None, fast=False, use_mlflow=True,
                        show=False, imputer_override=None,
                        include_arm=False):
    ISPY2_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ISPY2_FIG_DIR.mkdir(parents=True, exist_ok=True)
    ISPY2_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    n_rep_cv = 1 if fast else ISPY2_CV_REPEATS
    n_rep_imp = 6 if fast else ISPY2_IMPUTE_REPEATS
    n_splits = 3 if fast else ISPY2_MULTI_SPLIT_N
    do_tuning = not fast
    do_nested = not fast

    _banner("ISPY2 v8.2 STEP 1  LOAD")
    path = find_ispy2_data_path(data_path)
    df = pd.read_csv(path)
    X, y = _ispy2_clean(df, include_arm=include_arm)
    print(f"Loaded: {df.shape} | Predictors: {X.shape[1]} | pCR rate: {100*y.mean():.1f}%")
    print(f"Arm included: {include_arm} | XGBoost: {HAS_XGBOOST}")
    print(f"Models ({len(ISPY2_MODEL_SPECS)}): {list(ISPY2_MODEL_SPECS.keys())}")
    print(f"XGBoost scale_pos_weight: {ISPY2_SCALE_POS_WEIGHT}")

    print("\n--- MP LEAKAGE CHECK ---")
    mp_corr = _check_mp_leakage(X, y)
    if mp_corr is not None:
        print(f"MP ↔ pCR correlation: {mp_corr:.3f}")

    _banner("ISPY2 v8.2 STEP 2  SPLIT")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=ISPY2_TEST_SIZE, stratify=y, random_state=ISPY2_RANDOM_STATE)
    print(f"Train: {X_train.shape} pos={int(y_train.sum())} | "
          f"Test: {X_test.shape} pos={int(y_test.sum())}")

    _banner("ISPY2 v8.2 STEP 3  IMPUTER BENCHMARK")
    cats = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    X_enc, cat_idx = _ispy2_encode_for_benchmark(X_train, cats)
    raw = evaluate_ispy2_imputers(X_enc, cat_idx, n_repeats=n_rep_imp)
    imp_summary = summarize_ispy2_imputers(raw)
    print(imp_summary.to_string())
    imputer_name = imputer_override or choose_ispy2_imputer(imp_summary)
    print(f"\n>>> Chosen imputer: {imputer_name}")
    plot_ispy2_imputers(imp_summary, show=show)

    _banner(f"ISPY2 v8.2 STEP 4  CV GRID ({len(ISPY2_MODEL_SPECS)} models)")
    cv_folds = run_ispy2_cv_grid(X_train, y_train, imputer_name, n_repeats=n_rep_cv)
    cv_summary = summarize_ispy2_cv(cv_folds)
    bpm = rank_ispy2_models(select_best_ispy2_config(cv_summary))
    print("\n>>> Best strategy per model:")
    print(bpm[["model", "strategy", "f1", "recall", "precision", "roc_auc",
               "average_precision", "final_rank_score"]].round(3).to_string(index=False))
    plot_ispy2_strategies(cv_summary, show=show)
    plot_ispy2_boxplots(cv_folds, bpm, show=show)
    plot_ispy2_heatmap(bpm, show=show)

    _banner("ISPY2 v8.2 STEP 5  STATS TESTS")
    tests = stats_tests_ispy2(cv_folds, bpm)
    print(f"Friedman: stat={tests['friedman_stat']:.3f}, p={tests['friedman_p']:.4f}")
    print(tests["pairwise"].to_string(index=False))

    best_row = bpm.iloc[0]
    tuned = {}
    nested = pd.DataFrame()
    if do_tuning:
        _banner("ISPY2 v8.2 STEP 5b  TUNING (top 2)")
        top = bpm.head(ISPY2_TUNE_TOP_K)
        tuned = tune_ispy2_models(X_train, y_train, top, imputer_name)
        if do_nested:
            _banner("ISPY2 v8.2 STEP 5c  NESTED CV")
            nested = nested_cv_ispy2(X_train, y_train, top, imputer_name)
            if len(nested) > 0:
                best_row = nested.iloc[0]
                print(f"\n>>> Nested best: {best_row['model']} | {best_row['strategy']}")
                print(nested[["model", "strategy", "f1", "f1_std", "roc_auc"]].round(3).to_string(index=False))

    _banner("ISPY2 v8.2 STEP 6  FINAL EVALUATION")
    best_model_name = best_row["model"]
    best_strategy = best_row["strategy"]
    if best_model_name in tuned:
        final_model = tuned[best_model_name]["search"].best_estimator_
        best_params = tuned[best_model_name]["best_params"]
    else:
        final_model = build_ispy2_pipeline(best_model_name, best_strategy, imputer_name)
        final_model.fit(X_train, y_train)
        best_params = {}

    oof_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=ISPY2_RANDOM_STATE)
    oof_proba = cross_val_predict(clone(final_model), X_train, y_train,
                                   cv=oof_cv, method="predict_proba")[:, 1]
    thr_oof, thr_table = choose_threshold_ispy2(y_train, oof_proba)
    print(f"\n>>> OOF threshold = {thr_oof:.2f}")
    print(f">>> Recommended    = {ISPY2_RECOMMENDED_THRESHOLD:.2f}")
    plot_ispy2_threshold(thr_table, thr_oof, ISPY2_RECOMMENDED_THRESHOLD, show=show)

    proba = final_model.predict_proba(X_test)[:, 1]
    m050 = metrics_at_threshold_ispy2(y_test, proba, ISPY2_RECOMMENDED_THRESHOLD)
    moof = metrics_at_threshold_ispy2(y_test, proba, thr_oof)
    print(f"\nTest @ 0.50:", {k: round(v, 3) for k, v in m050.items()})
    print(f"Test @ OOF({thr_oof:.2f}):", {k: round(v, 3) for k, v in moof.items()})

    cm = plot_ispy2_test_results(y_test, proba, ISPY2_RECOMMENDED_THRESHOLD,
                                  best_model_name, show=show)
    print("\nClassification report @ 0.50:")
    print(classification_report(y_test, (proba >= ISPY2_RECOMMENDED_THRESHOLD).astype(int),
                                  target_names=["No pCR", "pCR"], zero_division=0))
    ci = bootstrap_ci_ispy2(y_test, proba, ISPY2_RECOMMENDED_THRESHOLD)
    print("Bootstrap 95% CI:\n", ci.to_string())
    imp = feature_importance_ispy2(final_model, X_test, y_test)

    _banner(f"ISPY2 v8.2 STEP 7  MULTI-SPLIT ({n_splits} splits)")
    multi = multi_split_ispy2(X, y, imputer_name, best_model_name,
                               best_strategy, n_splits=n_splits)
    multi_sum = summarize_multi_split_ispy2(multi)
    print(multi_sum.to_string())
    plot_ispy2_multi_split(multi, show=show)

    _banner("ISPY2 v8.2 STEP 8  SAVE + MLFLOW")
    cv_summary.to_csv(ISPY2_OUTPUT_DIR / "cv_summary.csv", index=False)
    bpm.to_csv(ISPY2_OUTPUT_DIR / "best_per_model.csv", index=False)
    imp_summary.to_csv(ISPY2_OUTPUT_DIR / "imputer_summary.csv")
    multi.to_csv(ISPY2_OUTPUT_DIR / "multi_split.csv", index=False)
    multi_sum.to_csv(ISPY2_OUTPUT_DIR / "multi_split_summary.csv")
    thr_table.to_csv(ISPY2_OUTPUT_DIR / "threshold_table.csv", index=False)
    if len(nested) > 0:
        nested.to_csv(ISPY2_OUTPUT_DIR / "nested_cv.csv", index=False)

    model_path = ISPY2_MODEL_DIR / "ispy2_pcr_model.joblib"
    joblib.dump({"model": final_model, "imputer": imputer_name,
                 "best_model": best_model_name, "best_strategy": best_strategy,
                 "threshold": ISPY2_RECOMMENDED_THRESHOLD, "threshold_oof": thr_oof,
                 "best_params": best_params, "include_arm": include_arm,
                 "scale_pos_weight": ISPY2_SCALE_POS_WEIGHT}, model_path)
    with open(ISPY2_OUTPUT_DIR / "final_test_metrics.json", "w") as f:
        json.dump({"best_model": best_model_name, "best_strategy": best_strategy,
                   "best_params": {k: str(v) for k, v in best_params.items()},
                   "imputer": imputer_name,
                   "threshold_recommended": ISPY2_RECOMMENDED_THRESHOLD,
                   "threshold_oof": thr_oof,
                   "test_metrics_05": m050, "test_metrics_oof": moof,
                   "confusion_matrix": cm.tolist(),
                   "multi_split_summary": multi_sum.to_dict(),
                   "include_arm": include_arm,
                   "mp_leakage_corr": mp_corr,
                   "scale_pos_weight": ISPY2_SCALE_POS_WEIGHT}, f, indent=4, default=float)

    if use_mlflow:
        try:
            import mlflow
            mlflow.set_tracking_uri("sqlite:///mlflow.db")
            mlflow.set_experiment("ISPY2_pCR_Classification")
            with mlflow.start_run(run_name=f"ISPY2_{best_model_name}_v8.2"):
                mlflow.log_param("dataset", "ISPY2")
                mlflow.log_param("pipeline_version", "v8.2")
                mlflow.log_param("imputer", imputer_name)
                mlflow.log_param("best_model", best_model_name)
                mlflow.log_param("best_strategy", best_strategy)
                mlflow.log_param("threshold_recommended", ISPY2_RECOMMENDED_THRESHOLD)
                mlflow.log_param("threshold_oof", thr_oof)
                mlflow.log_param("include_arm", include_arm)
                mlflow.log_param("xgb_scale_pos_weight", ISPY2_SCALE_POS_WEIGHT)
                for k, v in best_params.items():
                    mlflow.log_param(f"best_{k}", str(v))
                for k, v in m050.items():
                    if k != "threshold": mlflow.log_metric(f"test_{k}_thr050", float(v))
                for k, v in moof.items():
                    if k != "threshold": mlflow.log_metric(f"test_{k}_thrOOF", float(v))
                for folder in (ISPY2_OUTPUT_DIR, ISPY2_FIG_DIR):
                    for f in sorted(folder.iterdir()):
                        if f.is_file(): mlflow.log_artifact(str(f))
                mlflow.log_artifact(str(model_path))
            print("MLflow logged.")
        except ImportError:
            pass

    print("\n========== ISPY2 PIPELINE v8.2 FINISHED ==========")
    return {
        "best_model": best_model_name, "best_strategy": best_strategy,
        "best_params": best_params,
        "imputer_name": imputer_name, "imputer_summary": imp_summary,
        "cv_summary": cv_summary, "cv_results": cv_summary,
        "best_per_model": bpm, "tests": tests,
        "nested_cv": nested, "tuning_results": tuned,
        "test_metrics": m050, "test_metrics_05": m050, "test_metrics_oof": moof,
        "threshold": ISPY2_RECOMMENDED_THRESHOLD, "threshold_oof": thr_oof,
        "threshold_table": thr_table,
        "confusion_matrix": cm, "bootstrap_ci": ci, "importance": imp,
        "multi_split": multi, "multi_split_summary": multi_sum,
        "final_model": final_model, "model": final_model,
        "y_test": y_test, "test_proba": proba,
        "mp_leakage_corr": mp_corr, "include_arm": include_arm,
        "scale_pos_weight": ISPY2_SCALE_POS_WEIGHT,
    }


# ==========================================================================
# PART D — NOTEBOOK CONSUMPTION
# ==========================================================================

def execute_notebook(notebook_path="src/TDSP_Breast_Cancer_ANN_Taguchi-4 (1).ipynb",
                     timeout=14400, save=True):
    try:
        import nbformat
        from nbconvert.preprocessors import ExecutePreprocessor
    except ImportError:
        print("Install: pip install nbformat nbconvert ipykernel")
        return None
    nb_path = Path(notebook_path).resolve()
    if not nb_path.exists():
        for cand in PROJECT_ROOT.glob("src/*.ipynb"):
            nb_path = cand
            break
        if not nb_path.exists():
            raise FileNotFoundError(f"Notebook not found: {notebook_path}")
    print("=" * 70)
    print(f" CONSUMING NOTEBOOK: {nb_path}")
    print("=" * 70)
    with open(nb_path, encoding="utf-8") as f:
        nb = nbformat.read(f, as_version=4)
    print(f"Cells: {len(nb.cells)} | timeout: {timeout}s")
    ep = ExecutePreprocessor(timeout=timeout, kernel_name="python3")
    ep.preprocess(nb, {"metadata": {"path": str(nb_path.parent)}})
    if save:
        with open(nb_path, "w", encoding="utf-8") as f:
            nbformat.write(nb, f)
        print(f"Outputs saved to: {nb_path}")
    print("=" * 70)
    print(" NOTEBOOK CONSUMED SUCCESSFULLY")
    print("=" * 70)
    return nb


# ==========================================================================
# PART E — UNIFIED ENTRY POINT
# ==========================================================================

def _global_banner(text):
    print("\n" + "#" * 70 + f"\n# {text}\n" + "#" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline v8.2: WDBC + WPBC + ISPY2 (6 models, XGBoost balanced)")
    parser.add_argument("--data", default=None, help="WPBC data path")
    parser.add_argument("--ispy2-data", default=None, help="ISPY2 CSV path")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--fast-fs", action="store_true")
    parser.add_argument("--no-mlflow", action="store_true")
    parser.add_argument("--only-wdbc", action="store_true")
    parser.add_argument("--only-wpbc", action="store_true")
    parser.add_argument("--only-ispy2", action="store_true")
    parser.add_argument("--show", action="store_true")
    parser.add_argument("--execute-notebook", action="store_true")
    parser.add_argument("--notebook",
                        default="src/TDSP_Breast_Cancer_ANN_Taguchi-4 (1).ipynb")
    parser.add_argument("--timeout", type=int, default=14400)
    parser.add_argument("--include-arm", action="store_true",
                        help="ISPY2: include Arm (treatment) as feature")
    args = parser.parse_args()

    if args.execute_notebook:
        _global_banner("PIPELINE CONSUMES NOTEBOOK")
        execute_notebook(args.notebook, timeout=args.timeout, save=True)
        return

    if sum([args.only_wdbc, args.only_wpbc, args.only_ispy2]) > 1:
        parser.error("Only one --only-* flag.")

    run_all = not any([args.only_wdbc, args.only_wpbc, args.only_ispy2])

    if run_all or args.only_wdbc:
        _global_banner("RUNNING WDBC PIPELINE")
        run_wdbc_pipeline()

    if run_all or args.only_wpbc:
        _global_banner("RUNNING WPBC PIPELINE (6 models)")
        run_pipeline(args.data, fast=args.fast,
                     use_mlflow=not args.no_mlflow,
                     show=args.show, fast_fs=args.fast_fs)

    if run_all or args.only_ispy2:
        _global_banner("RUNNING ISPY2 PIPELINE v8.2 (6 models, XGBoost balanced)")
        run_ispy2_pipeline(args.ispy2_data, fast=args.fast,
                            use_mlflow=not args.no_mlflow,
                            show=args.show,
                            include_arm=args.include_arm)

    print("\n" + "=" * 70)
    print(" ALL PIPELINES FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()