"""
==========================================================================
 pipeline_wdbc_wpbc.py  (v4)
 Unified pipeline: WDBC + WPBC (5 models) + ISPY2 (4 models)

 CHANGELOG v4 (WPBC only):
    Threshold: 0.50 recommended, OOF-optimized reported for comparison
    Multi-split evaluation: 10 random stratified splits (mean ± std)
    Feature selection: k ∈ {0, 8, 12, 16, 20} — full comparison
    VotingClassifier: GaussianNB + LogisticRegression + ExtraTrees
    Feature selection stability: frequency across 25 CV folds
    4 models + Voting = 5 models, 3 strategies — kept
    WDBC data has no missing values; Taguchi ANN training is retained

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

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    ExtraTreesRegressor,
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
#  XAI — SHAP + LIME (post-training; does not alter model fitting)
# ==========================================================================
def run_xai_analysis(dataset_name, predict_proba_fn, X_train, X_test, output_dir,
                     positive_class_name, max_background=40, max_explain=20):
    """Run SHAP and LIME on original columns using a numeric, reversible view.

    Categorical values are encoded only for the explainers and decoded before
    calling the fitted sklearn pipeline. Constant columns are excluded from
    LIME perturbations to avoid scipy's truncated-normal scale=0 error.
    This function does not refit or modify the predictive model.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    X_train = pd.DataFrame(X_train).reset_index(drop=True).copy()
    X_test = pd.DataFrame(X_test).reset_index(drop=True).copy()
    if X_train.empty or X_test.empty:
        print(f"[XAI:{dataset_name}] Empty train/test data; skipped.")
        return []

    # Detect categorical columns from their actual dtype. In ISPY2, Arm/HR/
    # HER2/MP are explicitly strings; in WPBC the clinical predictors are numeric.
    categorical_cols = [
        c for c in X_train.columns
        if (pd.api.types.is_object_dtype(X_train[c])
            or isinstance(X_train[c].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(X_train[c]))
    ]
    numeric_cols = [c for c in X_train.columns if c not in categorical_cols]

    # Stable categorical mappings learned from TRAIN only; missing values get
    # their own category so they cannot collide with the first observed class.
    category_values = {}
    category_to_code = {}
    for col in categorical_cols:
        vals = X_train[col].astype(object).where(X_train[col].notna(), "__XAI_MISSING__")
        cats = list(pd.unique(vals))
        if "__XAI_MISSING__" not in cats:
            cats.append("__XAI_MISSING__")
        category_values[col] = cats
        category_to_code[col] = {v: i for i, v in enumerate(cats)}

    def encode_frame(frame):
        out = pd.DataFrame(index=frame.index)
        for col in X_train.columns:
            if col in categorical_cols:
                vals = frame[col].astype(object).where(
                    frame[col].notna(), "__XAI_MISSING__")
                mapping = category_to_code[col]
                out[col] = vals.map(mapping).fillna(mapping["__XAI_MISSING__"]).astype(float)
            else:
                out[col] = pd.to_numeric(frame[col], errors="coerce")
        return out.astype(float)

    def decode_frame(array):
        arr = np.asarray(array, dtype=float)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        frame = pd.DataFrame(index=np.arange(len(arr)), columns=X_train.columns)
        for j, col in enumerate(X_train.columns):
            if col in categorical_cols:
                cats = category_values[col]
                decoded = []
                for value in arr[:, j]:
                    idx = int(np.clip(np.rint(value), 0, len(cats) - 1))
                    item = cats[idx]
                    decoded.append(np.nan if item == "__XAI_MISSING__" else item)
                frame[col] = decoded
            else:
                frame[col] = pd.to_numeric(pd.Series(arr[:, j]), errors="coerce")
        return frame

    X_train_num = encode_frame(X_train)
    X_test_num = encode_frame(X_test)
    rng = np.random.RandomState(42)
    bg_idx = rng.choice(len(X_train_num), size=min(max_background, len(X_train_num)),
                        replace=False)
    exp_idx = np.arange(min(max_explain, len(X_test_num)))
    background = X_train_num.iloc[bg_idx].copy()
    explain_data = X_test_num.iloc[exp_idx].copy()
    generated = []

    def predict_positive(data):
        frame = decode_frame(data)
        probabilities = np.asarray(predict_proba_fn(frame), dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] < 2:
            raise ValueError("predict_proba must return two class-probability columns.")
        return probabilities[:, 1]

    # SHAP uses the same numeric representation as LIME. Category codes are
    # decoded before prediction, so the classifier always receives original data.
    try:
        import shap
        masker = shap.maskers.Independent(background.to_numpy())
        explainer = shap.Explainer(predict_positive, masker, algorithm="permutation",
                                   feature_names=list(X_train.columns))
        max_evals = max(2 * X_train.shape[1] + 1, 2 * X_train.shape[1] + 5)
        shap_values = explainer(explain_data.to_numpy(), max_evals=max_evals)

        plt.figure(figsize=(10, 7))
        shap.plots.beeswarm(shap_values, max_display=min(20, X_train.shape[1]), show=False)
        plt.title(f"{dataset_name} — SHAP summary ({positive_class_name})")
        plt.tight_layout()
        path = output_dir / f"{dataset_name.lower()}_shap_summary.png"
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
        generated.append(path)

        plt.figure(figsize=(9, 6))
        shap.plots.bar(shap_values, max_display=min(20, X_train.shape[1]), show=False)
        plt.title(f"{dataset_name} — SHAP global importance")
        plt.tight_layout()
        path = output_dir / f"{dataset_name.lower()}_shap_bar.png"
        plt.savefig(path, dpi=180, bbox_inches="tight")
        plt.close()
        generated.append(path)

        try:
            plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap_values[0],
                                 max_display=min(15, X_train.shape[1]), show=False)
            plt.tight_layout()
            path = output_dir / f"{dataset_name.lower()}_shap_waterfall.png"
            plt.savefig(path, dpi=180, bbox_inches="tight")
            plt.close()
            generated.append(path)
        except Exception as exc:
            plt.close("all")
            print(f"[XAI:{dataset_name}] SHAP waterfall skipped: {exc}")
        print(f"[XAI:{dataset_name}] SHAP explanations saved.")
    except ImportError:
        print(f"[XAI:{dataset_name}] SHAP is not installed; run: pip install shap")
    except Exception as exc:
        plt.close("all")
        print(f"[XAI:{dataset_name}] SHAP failed (pipeline continues): {exc}")

    # LIME requires finite numeric data. Fill numeric NaNs with TRAIN medians
    # for perturbation generation; the fitted model's own imputer remains intact.
    try:
        from lime.lime_tabular import LimeTabularExplainer
        lime_train = X_train_num.copy()
        lime_test = X_test_num.iloc[exp_idx].copy()
        numeric_fill = {}
        for col in numeric_cols:
            median = pd.to_numeric(lime_train[col], errors="coerce").median()
            if not np.isfinite(median):
                median = 0.0
            numeric_fill[col] = float(median)
            lime_train[col] = pd.to_numeric(lime_train[col], errors="coerce").fillna(median)
            lime_test[col] = pd.to_numeric(lime_test[col], errors="coerce").fillna(median)

        # Remove constant/nearly constant columns from LIME: scipy's truncated
        # normal sampler requires a strictly positive scale parameter.
        active_cols = []
        for col in X_train.columns:
            vals = pd.to_numeric(lime_train[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(vals).all() and np.nanstd(vals) > 1e-8:
                active_cols.append(col)
        if not active_cols:
            raise ValueError("No variable feature remains for LIME after removing constants.")

        train_lime = lime_train[active_cols].to_numpy(dtype=float)
        test_lime = lime_test[active_cols].to_numpy(dtype=float)
        lime_categorical_features = [i for i, col in enumerate(active_cols)
                                     if col in categorical_cols]
        lime_categorical_names = {}
        for i, col in enumerate(active_cols):
            if col in categorical_cols:
                lime_categorical_names[i] = {
                    j: str(value) for j, value in enumerate(category_values[col])
                }

        # Reconstruct a complete original-row frame; unchanged/dropped features
        # retain the selected test patient's original values.
        base_row = X_test.iloc[int(exp_idx[0])].copy()
        def lime_predict(array):
            arr = np.asarray(array, dtype=float)
            frame = pd.DataFrame([base_row.to_dict()] * len(arr))
            for j, col in enumerate(active_cols):
                if col in categorical_cols:
                    cats = category_values[col]
                    decoded = []
                    for value in arr[:, j]:
                        item = cats[int(np.clip(np.rint(value), 0, len(cats) - 1))]
                        decoded.append(np.nan if item == "__XAI_MISSING__" else item)
                    frame[col] = decoded
                else:
                    frame[col] = arr[:, j]
            return np.asarray(predict_proba_fn(frame), dtype=float)

        explainer = LimeTabularExplainer(
            training_data=train_lime,
            feature_names=active_cols,
            class_names=["Classe négative", positive_class_name],
            categorical_features=lime_categorical_features,
            categorical_names=lime_categorical_names,
            mode="classification", discretize_continuous=True,
            random_state=42,
        )
        explanation = explainer.explain_instance(
            test_lime[0], lime_predict,
            num_features=min(15, len(active_cols)), labels=(1,), num_samples=3000,
        )
        path = output_dir / f"{dataset_name.lower()}_lime_local.html"
        explanation.save_to_file(str(path))
        fig = explanation.as_pyplot_figure(label=1)
        fig.set_size_inches(10, 6)
        fig.tight_layout()
        png_path = output_dir / f"{dataset_name.lower()}_lime_local.png"
        fig.savefig(png_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        generated.extend([path, png_path])
        print(f"[XAI:{dataset_name}] LIME local explanation saved.")
    except ImportError:
        print(f"[XAI:{dataset_name}] LIME is not installed; run: pip install lime")
    except Exception as exc:
        plt.close("all")
        print(f"[XAI:{dataset_name}] LIME failed (pipeline continues): {exc}")

    if generated:
        pd.DataFrame({"artifact": [str(x) for x in generated]}).to_csv(
            output_dir / "xai_artifacts.csv", index=False)
    return generated


# ==========================================================================
#  PART A — WDBC PIPELINE (ANN + KNN + GRADIENT BOOSTING)
#  Méthodologie intégrée depuis le fichier fourni par l'utilisateur.
# ==========================================================================

def run_wdbc_pipeline():
    """Compare ANN, KNN et Gradient Boosting sur validation, puis évalue le test indépendant."""
    import json
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix,
        f1_score, precision_score, recall_score, roc_auc_score,
    )
    from sklearn.model_selection import train_test_split
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler

    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    # ============================================================
    # 1. CONFIGURATION
    # ============================================================

    ROOT = PROJECT_ROOT
    DATA_PATH = (
        ROOT / "data" / "raw"
        / "breast+cancer+wisconsin+diagnostic (3)"
        / "wdbc.data"
    )
    OUTPUT_DIR = ROOT / "data" / "processed" / "model_comparison"
    MODEL_DIR = ROOT / "models"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    PARTITIONS = {
        "50_25_25": (0.50, 0.25, 0.25),
        "60_20_20": (0.60, 0.20, 0.20),
        "70_15_15": (0.70, 0.15, 0.15),
        "80_10_10": (0.80, 0.10, 0.10),
    }
    SELECTION_SEEDS = list(range(42, 52))
    FINAL_SEEDS = list(range(1000, 1030))

    ANN_NEURONS = list(range(10, 21))
    KNN_NEIGHBORS = [3, 5, 7, 9, 11]
    GB_CONFIGS = [
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 1},
        {"n_estimators": 100, "learning_rate": 0.10, "max_depth": 1},
        {"n_estimators": 100, "learning_rate": 0.05, "max_depth": 2},
        {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 2},
    ]

    ANN_PARAMS = {
        "activation": "logistic",
        "solver": "lbfgs",
        "alpha": 0.0001,
        "max_iter": 10000,
        "max_fun": 50000,
        "tol": 1e-7,
    }


    # ============================================================
    # 2. DONNEES ET PARTITIONS
    # ============================================================

    def load_dataset():
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset introuvable : {DATA_PATH}")

        df = pd.read_csv(DATA_PATH, header=None)
        y = df.iloc[:, 1].map({"B": 0, "M": 1})
        if y.isna().any():
            raise ValueError("Diagnostic inconnu dans le dataset.")

        X = df.iloc[:, 2:32].astype(float).copy()
        measures = [
            "radius", "texture", "perimeter", "area", "smoothness",
            "compactness", "concavity", "concave_points", "symmetry",
            "fractal_dimension",
        ]
        groups = ["mean", "se", "worst"]
        X.columns = [
            f"{measure}_{group}"
            for group in groups
            for measure in measures
        ]

        print("=" * 72)
        print("CHARGEMENT DU DATASET WDBC")
        print("=" * 72)
        print(f"Observations        : {len(X)}")
        print(f"Variables médicales : {X.shape[1]}")
        print(f"Cas bénins (B=0)    : {(y == 0).sum()}")
        print(f"Cas malins (M=1)    : {(y == 1).sum()}")
        print("Identifiant ID      : exclu")
        return X, y.astype(int)


    def make_split(X, y, ratios, seed):
        train_ratio, val_ratio, test_ratio = ratios
        X_train, X_rest, y_train, y_rest = train_test_split(
            X, y, train_size=train_ratio, random_state=seed, stratify=y
        )
        relative_test_size = test_ratio / (val_ratio + test_ratio)
        X_val, X_test, y_val, y_test = train_test_split(
            X_rest, y_rest, test_size=relative_test_size,
            random_state=seed + 10000, stratify=y_rest
        )
        return {
            "X_train": X_train.to_numpy(),
            "X_val": X_val.to_numpy(),
            "X_test": X_test.to_numpy(),
            "y_train": y_train.to_numpy(),
            "y_val": y_val.to_numpy(),
            "y_test": y_test.to_numpy(),
            "feature_names": list(X.columns),
            "sizes": {
                "train": len(y_train),
                "validation": len(y_val),
                "test": len(y_test),
            },
        }


    # ============================================================
    # 3. PIPELINES DES MODELES
    # ============================================================

    def build_pipeline(model_name, config, seed):
        if model_name == "ANN":
            estimator = MLPClassifier(
                hidden_layer_sizes=(int(config["neurones"]),),
                random_state=seed,
                **ANN_PARAMS,
            )
            scaler = MinMaxScaler(feature_range=(-1, 1))
        elif model_name == "KNN":
            estimator = KNeighborsClassifier(
                n_neighbors=int(config["k"]),
                weights="distance",
                metric="minkowski",
                p=2,
            )
            scaler = MinMaxScaler(feature_range=(-1, 1))
        elif model_name == "GradientBoosting":
            estimator = GradientBoostingClassifier(
                n_estimators=int(config["n_estimators"]),
                learning_rate=float(config["learning_rate"]),
                max_depth=int(config["max_depth"]),
                random_state=seed,
            )
            # Le boosting d'arbres n'a pas besoin de normalisation.
            scaler = "passthrough"
        else:
            raise ValueError(f"Modèle inconnu : {model_name}")

        return Pipeline([("scaler", scaler), ("model", estimator)])


    def candidate_configs():
        candidates = []
        for n in ANN_NEURONS:
            candidates.append(("ANN", {"neurones": n}))
        for k in KNN_NEIGHBORS:
            candidates.append(("KNN", {"k": k}))
        for index, cfg in enumerate(GB_CONFIGS, start=1):
            candidates.append(("GradientBoosting", {"config_id": index, **cfg}))
        return candidates


    # ============================================================
    # 4. COMPARAISON SUR VALIDATION
    # ============================================================

    def select_best_model(X, y):
        print("\n" + "=" * 72)
        print("ETAPE 1 - COMPARAISON ANN / KNN / GRADIENT BOOSTING")
        print("=" * 72)
        print("Même partitions et mêmes graines pour les trois modèles.")
        print(f"Répétitions par configuration : {len(SELECTION_SEEDS)}")
        print("Critère de sélection : accuracy moyenne de validation.")
        print("Le jeu de test n'est pas utilisé.\n")

        candidates = candidate_configs()
        all_results = []

        for partition_name, ratios in PARTITIONS.items():
            print(f"\n--- Partition {partition_name} ---")
            for model_name, config in candidates:
                train_scores, val_scores = [], []

                for seed in SELECTION_SEEDS:
                    data = make_split(X, y, ratios, seed)
                    pipe = build_pipeline(model_name, config, seed)
                    pipe.fit(data["X_train"], data["y_train"])
                    train_scores.append(
                        accuracy_score(data["y_train"], pipe.predict(data["X_train"]))
                    )
                    val_scores.append(
                        accuracy_score(data["y_val"], pipe.predict(data["X_val"]))
                    )

                row = {
                    "partition": partition_name,
                    "model": model_name,
                    **config,
                    "mean_train_accuracy": float(np.mean(train_scores)),
                    "mean_validation_accuracy": float(np.mean(val_scores)),
                    "std_validation_accuracy": float(np.std(val_scores, ddof=1)),
                    "validation_scores": json.dumps(val_scores),
                }
                all_results.append(row)
                config_label = ", ".join(f"{k}={v}" for k, v in config.items())
                print(
                    f"{model_name:<18} | {config_label:<48} | "
                    f"val={row['mean_validation_accuracy']:.4f} "
                    f"+/- {row['std_validation_accuracy']:.4f}"
                )

        results = pd.DataFrame(all_results)
        ranked = results.sort_values(
            ["mean_validation_accuracy", "std_validation_accuracy"],
            ascending=[False, True],
        ).reset_index(drop=True)

        # Résumé : meilleure configuration de chaque modèle pour chaque partition.
        best_per_family = (
            ranked.sort_values(
                ["mean_validation_accuracy", "std_validation_accuracy"],
                ascending=[False, True],
            )
            .groupby(["partition", "model"], as_index=False)
            .first()
        )
        best_per_family = best_per_family.sort_values(
            ["partition", "mean_validation_accuracy"],
            ascending=[True, False],
        )

        results.to_csv(OUTPUT_DIR / "all_model_experiments.csv", index=False)
        best_per_family.to_csv(
            OUTPUT_DIR / "comparison_by_partition.csv", index=False
        )
        ranked.head(20).to_csv(OUTPUT_DIR / "top_configurations.csv", index=False)

        print("\n" + "=" * 72)
        print("MEILLEUR MODELE DE CHAQUE PARTITION (VALIDATION MOYENNE)")
        print("=" * 72)
        cols = ["partition", "model", "mean_validation_accuracy",
                "std_validation_accuracy"]
        print(best_per_family[cols].to_string(index=False))

        best = ranked.iloc[0]
        selected = {
            "partition": str(best["partition"]),
            "model": str(best["model"]),
            "mean_validation_accuracy": float(best["mean_validation_accuracy"]),
            "std_validation_accuracy": float(best["std_validation_accuracy"]),
        }
        for key in ["neurones", "k", "config_id", "n_estimators",
                    "learning_rate", "max_depth"]:
            if key in best.index and pd.notna(best[key]):
                value = best[key]
                selected[key] = int(value) if key in {
                    "neurones", "k", "config_id", "n_estimators", "max_depth"
                } else float(value)

        print("\nCONFIGURATION GLOBALEMENT RETENUE")
        print(f"Partition : {selected['partition']}")
        print(f"Modèle    : {selected['model']}")
        print(f"Accuracy moyenne validation : "
              f"{selected['mean_validation_accuracy']:.4f}")
        print(f"Résultats détaillés : {OUTPUT_DIR}")
        return selected, best_per_family, ranked


    # ============================================================
    # 5. ENTRAINEMENT FINAL
    # ============================================================

    def selected_config(selected):
        if selected["model"] == "ANN":
            return {"neurones": selected["neurones"]}
        if selected["model"] == "KNN":
            return {"k": selected["k"]}
        return {
            "n_estimators": selected["n_estimators"],
            "learning_rate": selected["learning_rate"],
            "max_depth": selected["max_depth"],
        }


    def train_final(X, y, selected):
        print("\n" + "=" * 72)
        print("ETAPE 2 - ENTRAINEMENT FINAL")
        print("=" * 72)

        ratios = PARTITIONS[selected["partition"]]
        data = make_split(X, y, ratios, seed=2026)
        print(f"Partition : {selected['partition']}")
        print(f"Modèle    : {selected['model']}")
        print(f"Tailles   : train={data['sizes']['train']}, "
              f"validation={data['sizes']['validation']}, "
              f"test={data['sizes']['test']}")

        model_name = selected["model"]
        config = selected_config(selected)

        if model_name == "ANN":
            models, val_scores = [], []
            for i, seed in enumerate(FINAL_SEEDS, start=1):
                pipe = build_pipeline("ANN", config, seed)
                pipe.fit(data["X_train"], data["y_train"])
                val_acc = accuracy_score(
                    data["y_val"], pipe.predict(data["X_val"])
                )
                models.append(pipe)
                val_scores.append(float(val_acc))
                print(f"Réseau ANN {i:02d}/30 | validation accuracy={val_acc:.4f}")

            val_prob = np.mean(
                [m.predict_proba(data["X_val"]) for m in models], axis=0
            )
            val_pred = models[0].classes_[np.argmax(val_prob, axis=1)]
            val_accuracy = accuracy_score(data["y_val"], val_pred)
            print(f"Accuracy validation ensemble ANN : {val_accuracy:.4f}")
            final_artifact = {
                "model_type": "ANN_ensemble",
                "models": models,
                "feature_names": data["feature_names"],
                "selected": selected,
            }
            test_prob = np.mean(
                [m.predict_proba(data["X_test"]) for m in models], axis=0
            )
            classes = models[0].classes_
        else:
            model = build_pipeline(model_name, config, seed=2026)
            model.fit(data["X_train"], data["y_train"])
            val_pred = model.predict(data["X_val"])
            val_accuracy = accuracy_score(data["y_val"], val_pred)
            print(f"Accuracy validation {model_name} : {val_accuracy:.4f}")
            final_artifact = {
                "model_type": model_name,
                "model": model,
                "feature_names": data["feature_names"],
                "selected": selected,
            }
            test_prob = model.predict_proba(data["X_test"])
            classes = model.classes_

        test_pred = classes[np.argmax(test_prob, axis=1)]
        positive_index = list(classes).index(1)
        malignant_prob = test_prob[:, positive_index]
        return final_artifact, data, val_accuracy, test_pred, malignant_prob


    # ============================================================
    # 6. EVALUATION ET SAUVEGARDE
    # ============================================================

    def evaluate_and_save(X, selected, artifact, data, val_accuracy,
                          test_pred, malignant_prob):
        y_test = data["y_test"]
        metrics = {
            "accuracy": float(accuracy_score(y_test, test_pred)),
            "precision_malignant": float(
                precision_score(y_test, test_pred, pos_label=1, zero_division=0)
            ),
            "recall_malignant": float(
                recall_score(y_test, test_pred, pos_label=1, zero_division=0)
            ),
            "f1_malignant": float(
                f1_score(y_test, test_pred, pos_label=1, zero_division=0)
            ),
            "roc_auc": float(roc_auc_score(y_test, malignant_prob)),
        }

        print("\n" + "=" * 72)
        print("ETAPE 3 - EVALUATION FINALE SUR TEST")
        print("=" * 72)
        for name, value in metrics.items():
            print(f"{name:<25}: {value:.4f} ({value * 100:.2f} %)")

        cm = confusion_matrix(y_test, test_pred, labels=[0, 1])
        print("\nMatrice de confusion (lignes=réel, colonnes=prédit)")
        print("                 Prédit B   Prédit M")
        print(f"Réel B              {cm[0,0]:4d}       {cm[0,1]:4d}")
        print(f"Réel M              {cm[1,0]:4d}       {cm[1,1]:4d}")

        report = classification_report(
            y_test, test_pred, labels=[0, 1],
            target_names=["Benin (B)", "Malin (M)"], zero_division=0
        )
        print("\nRapport de classification\n" + report)

        model_path = MODEL_DIR / "wdbc_best_model.joblib"
        joblib.dump(artifact, model_path)

        pd.DataFrame({
            "y_true": y_test,
            "y_pred": test_pred,
            "probability_malignant": malignant_prob,
        }).to_csv(OUTPUT_DIR / "test_predictions.csv", index=False)

        pd.DataFrame(
            cm, index=["Reel_B", "Reel_M"], columns=["Predit_B", "Predit_M"]
        ).to_csv(OUTPUT_DIR / "confusion_matrix.csv")
        (OUTPUT_DIR / "classification_report.txt").write_text(
            report, encoding="utf-8"
        )

        summary = {
            "dataset": "WDBC",
            "observations": int(len(X)),
            "features": int(X.shape[1]),
            "ID_included": False,
            "selected_model": selected["model"],
            "selected_partition": selected["partition"],
            "selected_parameters": selected_config(selected),
            "selection_validation_mean": selected["mean_validation_accuracy"],
            "final_validation_accuracy": float(val_accuracy),
            "test_metrics": metrics,
            "confusion_matrix": cm.tolist(),
            "test_used_for_selection": False,
            "artifact": str(model_path),
        }
        summary_path = OUTPUT_DIR / "final_summary.json"
        summary_path.write_text(json.dumps(summary, indent=4), encoding="utf-8")

        try:
            import mlflow
            mlflow.set_tracking_uri(
                f"sqlite:///{(ROOT / 'mlflow.db').as_posix()}"
            )
            mlflow.set_experiment("WDBC_ANN_KNN_GradientBoosting")
            with mlflow.start_run(run_name="Best_model_comparison"):
                mlflow.log_params({
                    "selected_model": selected["model"],
                    "partition": selected["partition"],
                    "features": X.shape[1],
                    "id_included": False,
                    **{f"selected_{k}": v for k, v in selected_config(selected).items()},
                })
                mlflow.log_metrics({
                    "selection_validation_mean": selected["mean_validation_accuracy"],
                    "final_validation_accuracy": val_accuracy,
                    **{f"test_{k}": v for k, v in metrics.items()},
                })
                for filename in [
                    "all_model_experiments.csv",
                    "comparison_by_partition.csv",
                    "top_configurations.csv",
                    "test_predictions.csv",
                    "confusion_matrix.csv",
                    "classification_report.txt",
                    "final_summary.json",
                ]:
                    mlflow.log_artifact(str(OUTPUT_DIR / filename))
                mlflow.log_artifact(str(model_path))
            print("MLflow : résultats enregistrés.")
        except ImportError:
            print("MLflow non installé : fichiers locaux sauvegardés.")

        print(f"\nComparaison par partition : {OUTPUT_DIR / 'comparison_by_partition.csv'}")
        print(f"Toutes les expériences    : {OUTPUT_DIR / 'all_model_experiments.csv'}")
        print(f"Résumé final              : {summary_path}")
        print(f"Modèle final              : {model_path}")
        print("\nATTENTION : le score test est celui du modèle sélectionné, "
              "pas une preuve que ce modèle sera toujours le meilleur.")


    X, y = load_dataset()
    selected, _, _ = select_best_model(X, y)
    artifact, data, val_accuracy, test_pred, malignant_prob = train_final(
        X, y, selected
    )
    evaluate_and_save(
        X, selected, artifact, data, val_accuracy, test_pred, malignant_prob
    )
    X_train_xai = pd.DataFrame(data["X_train"], columns=data["feature_names"])
    X_test_xai = pd.DataFrame(data["X_test"], columns=data["feature_names"])
    def wdbc_predict_proba(frame):
        if artifact["model_type"] == "ANN_ensemble":
            return np.mean([m.predict_proba(frame.to_numpy()) for m in artifact["models"]], axis=0)
        return artifact["model"].predict_proba(frame.to_numpy())
    run_xai_analysis(
        "WDBC", wdbc_predict_proba, X_train_xai, X_test_xai,
        ROOT / "reports" / "xai" / "wdbc", "Malin (M)"
    )
    print("\n" + "=" * 72)
    print("WDBC PIPELINE TERMINE")
    print("=" * 72)
    print(f"Meilleur modèle : {selected['model']}")
    print(f"Partition       : {selected['partition']}")
    print("Le test n'a pas servi à choisir le modèle.")
    return {"selected_model": selected["model"],
            "selected_partition": selected["partition"],
            "validation_accuracy": selected["mean_validation_accuracy"]}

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

# Only data-driven imputers are compared: KNN and iterative tree/forest models.
# Mean/median baselines are intentionally excluded from the training pipeline.
IMPUTER_CANDIDATES = [
    "knn_k3", "knn_k5", "knn_k7",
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


class PredictiveCategoricalImputer(BaseEstimator, TransformerMixin):
    """Impute categorical columns with RandomForest classifiers.

    Each column with missing values is predicted from the other categorical
    columns. A modal fallback is used only when a target column has too few
    observed classes or no usable predictors; no numeric mean/median is used.
    """
    def __init__(self, n_estimators=160, random_state=RANDOM_STATE):
        self.n_estimators = n_estimators
        self.random_state = random_state

    @staticmethod
    def _frame(X):
        frame = pd.DataFrame(X).copy()
        for col in frame.columns:
            frame[col] = frame[col].astype(object)
            frame[col] = frame[col].where(pd.notna(frame[col]), "__MISSING__")
            frame[col] = frame[col].astype(str)
        return frame

    def fit(self, X, y=None):
        frame = self._frame(X)
        self.columns_ = list(frame.columns)
        self.models_ = {}
        self.fallbacks_ = {}
        for col in self.columns_:
            missing_token = "__MISSING__"
            observed = frame[col] != missing_token
            labels = frame.loc[observed, col]
            if labels.empty:
                self.fallbacks_[col] = "__UNKNOWN__"
                continue
            self.fallbacks_[col] = labels.mode().iloc[0]
            predictors = [c for c in self.columns_ if c != col]
            if len(predictors) == 0 or labels.nunique() < 2:
                continue
            encoder = OneHotEncoder(handle_unknown="ignore")
            X_fit = encoder.fit_transform(frame.loc[observed, predictors])
            model = RandomForestClassifier(
                n_estimators=self.n_estimators,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                n_jobs=1,
                random_state=self.random_state,
            )
            model.fit(X_fit, labels)
            self.models_[col] = (predictors, encoder, model)
        return self

    def transform(self, X):
        frame = self._frame(X)
        frame = frame.reindex(columns=self.columns_, fill_value="__MISSING__")
        for col in self.columns_:
            missing = frame[col] == "__MISSING__"
            if not missing.any():
                continue
            if col in self.models_:
                predictors, encoder, model = self.models_[col]
                encoded = encoder.transform(frame.loc[missing, predictors])
                frame.loc[missing, col] = model.predict(encoded)
            else:
                frame.loc[missing, col] = self.fallbacks_[col]
        return frame.to_numpy(dtype=object)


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
    """Create a predictive imputer; no mean/median replacement is used."""
    if name.startswith("knn_k"):
        return KNNImputer(n_neighbors=int(name.replace("knn_k", "")))
    if name.startswith("tree_d"):
        depth = int(name.replace("tree_d", ""))
        return IterativeImputer(
            estimator=DecisionTreeRegressor(
                max_depth=depth, min_samples_leaf=3,
                random_state=random_state),
            max_iter=10, initial_strategy="constant", fill_value=0.0,
            random_state=random_state, skip_complete=True)
    if name == "forest":
        return IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=120, min_samples_leaf=2, max_features=0.9,
                n_jobs=1, random_state=random_state),
            max_iter=8, initial_strategy="constant", fill_value=0.0,
            random_state=random_state, skip_complete=True,
            tol=1e-3)
    raise ValueError(
        f"Unknown imputer '{name}'. Use KNN or a tree/forest predictive imputer.")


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


def summarize_imputers(raw, baseline=None):
    pivot = raw.pivot_table(index=["column", "repeat"], columns="imputer", values="nrmse")
    out = raw.groupby("imputer").agg(nrmse_mean=("nrmse", "mean"),
                                     nrmse_std=("nrmse", "std"),
                                     mae_mean=("mae", "mean"),
                                     rmse_mean=("rmse", "mean"))
    # Pairwise significance is reported against the best predictive method,
    # not against a mean/median baseline.
    best_name = out["nrmse_mean"].idxmin()
    pvals = {}
    for name in pivot.columns:
        if name == best_name:
            pvals[name] = np.nan
            continue
        try:
            pvals[name] = stats.wilcoxon(pivot[name], pivot[best_name]).pvalue
        except (ValueError, KeyError):
            pvals[name] = np.nan
    out[f"p_vs_{best_name}"] = pd.Series(pvals)
    return out.sort_values("nrmse_mean").round(4)


BASELINE_IMPUTERS = ()


def choose_imputer(summary, model_based_only=True):
    pool = summary.copy()
    if pool.empty:
        raise ValueError("No predictive imputer was successfully evaluated.")
    return pool["nrmse_mean"].idxmin()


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


# ---- B.7 pipelines (4 models + Voting) ----------------------------------
# MODEL_SPECS: name -> (estimator_class, params, supports_class_weight)
# For "Voting", class is None and third element is the string "special".
MODEL_SPECS = {
    # Five compact, complementary models suited to the small WPBC cohort.
    "LogisticRegression": (LogisticRegression, dict(max_iter=5000), True),
    "SVM_RBF":            (SVC, dict(kernel="rbf", probability=True), True),
    "ExtraTrees":          (ExtraTreesClassifier, dict(n_estimators=200, n_jobs=1), True),
    "GaussianNB":          (GaussianNB, dict(), False),
    "Voting":              (None, dict(), "special"),
}

PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.03, 0.1, 0.3, 1, 3, 10]},
    "SVM_RBF":            {"clf__C": [0.1, 1, 10],
                           "clf__gamma": ["scale", 0.01, 0.001]},
    "ExtraTrees":         {"clf__max_depth": [None, 3, 5, 10],
                           "clf__min_samples_leaf": [1, 3, 5],
                           "clf__max_features": ["sqrt", 0.3]},
    "GaussianNB":         {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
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


def build_voting_pipeline(strategy="none", imputer_name="forest",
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


def build_pipeline(model_name, strategy="none", imputer_name="forest",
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
        Xf_imp = pd.DataFrame(
            make_imputer("forest").fit_transform(Xf),
            columns=Xf.columns, index=Xf.index)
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

    _banner(f"STEP 7-8  CV GRID: 5 MODELS x STRATEGIES x "
            f"FEATURE SELECTION {fs_options}")
    cv_folds = run_cv_grid(X_train, y_train, imputer_name,
                           n_repeats=n_rep,
                           feature_selection_options=fs_options)
    cv_summary = summarize_cv(cv_folds)
    best_per_model = rank_models(select_best_config(cv_summary))

    print("\n>>> Best config per model (5 finalists):")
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

    # XAI post-training: keep the selected WPBC pipeline unchanged.
    run_xai_analysis(
        "WPBC", final_model.predict_proba, X_train, X_test,
        PROJECT_ROOT / "reports" / "xai" / "wpbc", "Récidive"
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
#  PART C — ISPY2 PIPELINE (methodology adapted from the user's attached file)
# ==========================================================================

ISPY2_DATA_CANDIDATES = [
    PROJECT_ROOT / "data" / "raw" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    PROJECT_ROOT / "data" / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
    Path.cwd() / "ISPY2-Imaging-Cohort-1-Clinical-Data.csv",
]
ISPY2_OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "ispy2"
ISPY2_FIG_DIR = PROJECT_ROOT / "reports" / "figures_ispy2"
ISPY2_MODEL_DIR = PROJECT_ROOT / "models"

ISPY2_NUMERIC_FEATURES = ["Age_at_Screening"]
ISPY2_CATEGORICAL_FEATURES = ["Arm", "HR", "HER2", "MP"]
ISPY2_FEATURES = ISPY2_NUMERIC_FEATURES + ISPY2_CATEGORICAL_FEATURES
ISPY2_TARGET = "pCR"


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
        "ISPY2 CSV not found. Put ISPY2-Imaging-Cohort-1-Clinical-Data.csv "
        "inside data/raw or pass --ispy2-data with its full path."
    )


ISPY2_IMPUTER_NAMES = ["KNN", "RandomForest_Iterative", "ExtraTrees_Iterative"]


def make_ispy2_pipeline(classifier, imputer_name="KNN"):
    """Encode ISPY2 predictors, impute encoded missing values, then classify."""
    encode = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), ISPY2_NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             ISPY2_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )

    if imputer_name == "KNN":
        imputer = KNNImputer(n_neighbors=10)
    elif imputer_name == "RandomForest_Iterative":
        imputer = IterativeImputer(
            estimator=RandomForestRegressor(
                n_estimators=120, min_samples_leaf=2,
                max_features=0.9, n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            max_iter=10,
            initial_strategy="mean",
            random_state=RANDOM_STATE,
            skip_complete=True,
        )
    elif imputer_name == "ExtraTrees_Iterative":
        imputer = IterativeImputer(
            estimator=ExtraTreesRegressor(
                n_estimators=120, min_samples_leaf=2,
                max_features=0.9, n_jobs=1,
                random_state=RANDOM_STATE,
            ),
            max_iter=10,
            initial_strategy="mean",
            random_state=RANDOM_STATE,
            skip_complete=True,
        )
    else:
        raise ValueError(f"Unknown ISPY2 imputer: {imputer_name}")

    return Pipeline([
        ("encode", encode),
        ("imputer", imputer),
        ("classifier", classifier),
    ])


def run_ispy2_pipeline(data_path=None, fast=False, use_mlflow=True):
    """
    ISPY2 pCR classification using the attached methodology:
    5 clinical predictors, KNN imputation, four tuned classifiers,
    nested cross-validation (outer 5x2, inner 3-fold), one final test.
    """
    from sklearn.metrics import (
        ConfusionMatrixDisplay, RocCurveDisplay, precision_score,
        recall_score, f1_score, balanced_accuracy_score,
    )

    for folder in (ISPY2_OUTPUT_DIR, ISPY2_FIG_DIR, ISPY2_MODEL_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    path = find_ispy2_data_path(data_path)
    df = pd.read_csv(path)

    missing = [c for c in ["Patient_ID", ISPY2_TARGET] + ISPY2_FEATURES
               if c not in df.columns]
    if missing:
        raise ValueError(f"Missing ISPY2 columns: {missing}")

    df = df[["Patient_ID", ISPY2_TARGET] + ISPY2_FEATURES].copy()
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()
    df["Arm"] = df["Arm"].astype("string").str.strip().astype(object)
    df["Age_at_Screening"] = pd.to_numeric(
        df["Age_at_Screening"], errors="coerce")
    df[ISPY2_TARGET] = pd.to_numeric(df[ISPY2_TARGET], errors="coerce")
    df = df.dropna(subset=[ISPY2_TARGET]).copy()

    if not df[ISPY2_TARGET].isin([0, 1]).all():
        raise ValueError("The pCR column must contain only 0 and 1.")
    df[ISPY2_TARGET] = df[ISPY2_TARGET].astype(int)

    for col in ["HR", "HER2", "MP"]:
        values = pd.to_numeric(df[col], errors="coerce")
        invalid = values.notna() & ~values.isin([0, 1])
        if invalid.any():
            raise ValueError(f"{col} must contain only 0/1 or missing values.")
        df[col] = values.map(lambda x: str(int(x)) if pd.notna(x) else np.nan)

    X = df[ISPY2_FEATURES].copy()
    y = df[ISPY2_TARGET].copy()

    print("\\n" + "=" * 70)
    print("ISPY2 — pCR CLASSIFICATION")
    print("=" * 70)
    print("Dataset:", path)
    print("Shape after cleaning:", df.shape)
    print("Duplicates removed:", duplicate_count)
    print("Features:", ISPY2_FEATURES)
    print("Class distribution:", y.value_counts().sort_index().to_dict())
    print("Missing values before imputation:", int(X.isna().sum().sum()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    baseline_accuracy = float((y_train.mode().iloc[0] == y_test).mean())
    print("Train:", X_train.shape, "| Test:", X_test.shape)
    print(f"Baseline test accuracy (majority class): {baseline_accuracy:.3f}")

    models = {
        "Logistic_Regression": (
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            {"classifier__C": [0.03, 0.1, 0.3, 1, 3]},
        ),
        "Random_Forest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {"classifier__min_samples_leaf": [10, 20, 30],
             "classifier__max_depth": [3, 5, None]},
        ),
        "SVM": (
            SVC(probability=True, random_state=RANDOM_STATE),
            {"classifier__C": [0.3, 1, 3],
             "classifier__gamma": ["scale", 0.05, 0.2]},
        ),
        "ANN_MLP": (
            MLPClassifier(max_iter=2000, random_state=RANDOM_STATE,
                          early_stopping=True),
            {"classifier__hidden_layer_sizes": [(8,), (15,)],
             "classifier__alpha": [0.1, 1.0, 3.0]},
        ),
    }

    outer_cv = RepeatedStratifiedKFold(
        n_splits=3 if fast else 5,
        n_repeats=1 if fast else 2,
        random_state=RANDOM_STATE,
    )
    inner_cv = StratifiedKFold(
        n_splits=3, shuffle=True, random_state=RANDOM_STATE
    )
    scoring = {
        "accuracy": "accuracy",
        "roc_auc": "roc_auc",
        "recall": "recall",
        "f1": "f1",
        "precision": "precision",
        "balanced_accuracy": "balanced_accuracy",
    }

    if use_mlflow:
        import mlflow
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
        mlflow.set_experiment("ISPY2-Comparaison-4-modeles")

    rows, fitted, fold_scores = [], {}, {}
    print("\\nComparing 3 imputation methods with 4 classifiers")
    for imputer_name in ISPY2_IMPUTER_NAMES:
        print(f"\\n===== IMPUTATION: {imputer_name} =====")
        for name, (estimator, grid) in models.items():
            print(f"\\nModel: {name}")
            pipeline = make_ispy2_pipeline(estimator, imputer_name)
            search = GridSearchCV(
                pipeline, grid, cv=inner_cv, scoring="accuracy", refit=True,
                n_jobs=1,
            )
            cv_results = cross_validate(
                search, X_train, y_train, cv=outer_cv, scoring=scoring,
                n_jobs=1, error_score="raise",
            )
            fold_scores[(name, imputer_name)] = cv_results["test_accuracy"]
            cv_accuracy = float(np.mean(cv_results["test_accuracy"]))
            cv_std = float(np.std(cv_results["test_accuracy"]))
            cv_auc = float(np.mean(cv_results["test_roc_auc"]))
            cv_recall = float(np.mean(cv_results["test_recall"]))

            search.fit(X_train, y_train)
            best_pipeline = search.best_estimator_
            probabilities = best_pipeline.predict_proba(X_test)[:, 1]
            predictions = best_pipeline.predict(X_test)
            test_metrics = {
                "test_accuracy": float(accuracy_score(y_test, predictions)),
                "test_balanced_accuracy": float(balanced_accuracy_score(y_test, predictions)),
                "test_precision": float(precision_score(y_test, predictions, zero_division=0)),
                "test_recall": float(recall_score(y_test, predictions, zero_division=0)),
                "test_f1": float(f1_score(y_test, predictions, zero_division=0)),
                "test_roc_auc": float(roc_auc_score(y_test, probabilities)),
            }
            print("Best parameters:", search.best_params_)
            print(f"CV accuracy: {cv_accuracy:.3f} +/- {cv_std:.3f} | "
                  f"CV AUC: {cv_auc:.3f} | CV recall: {cv_recall:.3f}")
            print("Test:", {k.replace("test_", ""): round(v, 3)
                            for k, v in test_metrics.items()})

            rows.append({
                "Model": name,
                "Imputer": imputer_name,
                "CV_Accuracy": cv_accuracy,
                "CV_Std": cv_std,
                "CV_AUC": cv_auc,
                "CV_Recall": cv_recall,
                **test_metrics,
                "best_params": str(search.best_params_),
            })
            fitted[(name, imputer_name)] = best_pipeline

            if use_mlflow:
                with mlflow.start_run(run_name=f"{name}_{imputer_name}"):
                    mlflow.log_params({
                        "model_name": name,
                        "imputation": imputer_name,
                        "features": ",".join(ISPY2_FEATURES),
                        "outer_cv": f"RepeatedStratifiedKFold_{5 if not fast else 3}x{2 if not fast else 1}",
                        "inner_cv": "StratifiedKFold_3",
                        "random_state": RANDOM_STATE,
                        **{k.replace("classifier__", "best_"): str(v)
                           for k, v in search.best_params_.items()},
                    })
                    mlflow.log_metrics({
                        "cv_accuracy_mean": cv_accuracy,
                        "cv_accuracy_std": cv_std,
                        "cv_roc_auc_mean": cv_auc,
                        "cv_recall_mean": cv_recall,
                        **test_metrics,
                    })

    results_df = pd.DataFrame(rows).sort_values(
        ["CV_Accuracy", "CV_AUC"], ascending=False
    ).reset_index(drop=True)
    best_name = str(results_df.iloc[0]["Model"])
    best_imputer = str(results_df.iloc[0]["Imputer"])
    best_pipeline = fitted[(best_name, best_imputer)]
    best_predictions = best_pipeline.predict(X_test)
    best_probabilities = best_pipeline.predict_proba(X_test)[:, 1]
    run_xai_analysis(
        "ISPY2", best_pipeline.predict_proba, X_train, X_test,
        ISPY2_FIG_DIR.parent / "xai" / "ispy2", "pCR"
    )
    cm = confusion_matrix(y_test, best_predictions)

    print("\\n" + "=" * 70)
    print("ISPY2 MODEL COMPARISON")
    print("=" * 70)
    display_cols = [
        "Model", "Imputer", "CV_Accuracy", "CV_Std", "CV_AUC", "CV_Recall",
        "test_accuracy", "test_precision", "test_recall", "test_f1",
        "test_roc_auc",
    ]
    print(results_df[display_cols].round(3).to_string(index=False))
    print("\\nBest combination by nested-CV accuracy:",
          best_name, "| Imputer:", best_imputer)
    print("Confusion matrix:\\n", cm)
    print(classification_report(
        y_test, best_predictions, target_names=["No pCR", "pCR"],
        zero_division=0,
    ))

    results_path = ISPY2_OUTPUT_DIR / "model_comparison.csv"
    metrics_path = ISPY2_OUTPUT_DIR / "best_test_metrics.json"
    report_path = ISPY2_OUTPUT_DIR / "classification_report.txt"
    model_path = ISPY2_MODEL_DIR / "ispy2_best_pipeline.joblib"
    results_df.to_csv(results_path, index=False)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "best_model": best_name,
            "best_imputer": best_imputer,
            "selection_metric": "nested_CV_accuracy",
            "test_metrics": results_df.iloc[0][[
                "test_accuracy", "test_balanced_accuracy", "test_precision",
                "test_recall", "test_f1", "test_roc_auc"
            ]].to_dict(),
            "features": ISPY2_FEATURES,
            "baseline_test_accuracy": baseline_accuracy,
            "confusion_matrix": cm.tolist(),
        }, f, indent=4, default=float)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(classification_report(
            y_test, best_predictions,
            target_names=["No pCR", "pCR"], zero_division=0,
        ))
        f.write("\\nConfusion matrix:\\n" + np.array2string(cm))
    joblib.dump({
        "model": best_pipeline,
        "feature_names": ISPY2_FEATURES,
        "target_mapping": {"No pCR": 0, "pCR": 1},
        "best_model": best_name,
        "best_imputer": best_imputer,
    }, model_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    plot_data = results_df.sort_values("CV_Accuracy")
    ax.barh(plot_data["Model"], plot_data["CV_Accuracy"],
            xerr=plot_data["CV_Std"], capsize=4)
    ax.axvline(baseline_accuracy, color="red", linestyle="--",
               label=f"Majority baseline = {baseline_accuracy:.3f}")
    ax.set_xlabel("Nested cross-validation accuracy")
    ax.set_title("ISPY2 — comparison of models and imputers")
    ax.legend()
    fig.tight_layout()
    comparison_fig = ISPY2_FIG_DIR / "model_comparison.png"
    fig.savefig(comparison_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    for name, fitted_model in fitted.items():
        RocCurveDisplay.from_estimator(
            fitted_model, X_test, y_test, ax=ax, name=name
        )
    ax.plot([0, 1], [0, 1], "k--", label="Chance")
    ax.set_title("ISPY2 — ROC curves on the test set")
    ax.legend(loc="lower right")
    fig.tight_layout()
    roc_fig = ISPY2_FIG_DIR / "roc_curves.png"
    fig.savefig(roc_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["No pCR", "pCR"]
    ).plot(ax=ax, colorbar=False)
    ax.set_title(f"ISPY2 — confusion matrix ({best_name})")
    fig.tight_layout()
    cm_fig = ISPY2_FIG_DIR / "best_confusion_matrix.png"
    fig.savefig(cm_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)

    if use_mlflow:
        with mlflow.start_run(run_name=f"ISPY2_best_{best_name}"):
            mlflow.log_param("dataset", "ISPY2")
            mlflow.log_param("target", "pCR")
            mlflow.log_param("best_model", best_name)
            mlflow.log_param("best_imputer", best_imputer)
            mlflow.log_param("features", ",".join(ISPY2_FEATURES))
            mlflow.log_param("imputation", best_imputer)
            for metric, value in results_df.iloc[0][[
                "test_accuracy", "test_balanced_accuracy", "test_precision",
                "test_recall", "test_f1", "test_roc_auc"
            ]].items():
                mlflow.log_metric(metric, float(value))
            for artifact in [
                results_path, metrics_path, report_path, model_path,
                comparison_fig, roc_fig, cm_fig,
            ]:
                mlflow.log_artifact(str(artifact))

    print("\\nISPY2 pipeline finished.")
    print("Tables:", ISPY2_OUTPUT_DIR)
    print("Figures:", ISPY2_FIG_DIR)
    print("Model:", model_path)
    return {
        "best_model": best_name,
        "best_imputer": best_imputer,
        "cv_results": results_df,
        "confusion_matrix": cm,
        "test_metrics": results_df.iloc[0][display_cols].to_dict(),
        "model": best_pipeline,
    }


# ==========================================================================
#  PART D — UNIFIED ENTRY POINT
# ==========================================================================

def _global_banner(text):
    print("\n" + "#" * 70 + f"\n# {text}\n" + "#" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="Unified pipeline: WDBC + WPBC + ISPY2"
    )
    parser.add_argument("--data", default=None, help="WPBC data path")
    parser.add_argument("--ispy2-data", default=None, help="ISPY2 CSV path")
    parser.add_argument("--fast", action="store_true", help="Use reduced CV for WPBC and ISPY2")
    parser.add_argument("--fast-fs", action="store_true", help="Reduce WPBC feature-selection options")
    parser.add_argument("--no-mlflow", action="store_true", help="Disable MLflow tracking")
    parser.add_argument("--only-wdbc", action="store_true")
    parser.add_argument("--only-wpbc", action="store_true")
    parser.add_argument("--only-ispy2", action="store_true")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    selected = [args.only_wdbc, args.only_wpbc, args.only_ispy2]
    if sum(selected) > 1:
        parser.error("Use only one of --only-wdbc, --only-wpbc or --only-ispy2.")

    use_mlflow = not args.no_mlflow
    if not args.only_wpbc and not args.only_ispy2:
        _global_banner("PIPELINE 1/3 — WDBC (ANN + KNN + Gradient Boosting)")
        run_wdbc_pipeline()

    if not args.only_wdbc and not args.only_ispy2:
        _global_banner("PIPELINE 2/3 — WPBC")
        run_pipeline(args.data, fast=args.fast, use_mlflow=use_mlflow,
                     show=args.show, fast_fs=args.fast_fs)

    if not args.only_wdbc and not args.only_wpbc:
        _global_banner("PIPELINE 3/3 — ISPY2 (pCR CLASSIFICATION)")
        run_ispy2_pipeline(data_path=args.ispy2_data, fast=args.fast,
                           use_mlflow=use_mlflow)

    print("\n" + "=" * 70)
    print("SELECTED PIPELINE(S) FINISHED")
    print("=" * 70)


if __name__ == "__main__":
    main()
