# ============================================================
# Classification script for: nodal graph metrics    -> 600 features
# Each feature type is expected for magnitude and phase,
# with 3 frequency bands.
# Standard CV: fixed train/test split, GridSearchCV on training set
# Nested CV: 5 outer folds x 5 inner folds
#
#   local_mag   : (subjects, 3 bands, 6 nodal metrics, 100 nodes)
#   local_phase : (subjects, 3 bands, 6 nodal metrics, 100 nodes)
#   local_names : names of the 6 nodal metrics
#
# Examples:
#   python Classification_graph_nodal_by_metric.py --cv standard --n-jobs 2
#   python Classification_graph_nodal_by_metric.py --cv nested --n-jobs 2
# ============================================================

import argparse
import json
import time
import h5py
import joblib
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, make_scorer


# ============================================================
# 1. COMMAND-LINE ARGUMENTS
# ============================================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--cv",
    default="nested",
    choices=["standard", "nested"],
    help="Validation strategy.",
)

parser.add_argument(
    "--n-jobs",
    type=int,
    default=1,
    help="Parallel jobs used by GridSearchCV. Default: 1.",
)

args = parser.parse_args()

CV_TYPE = args.cv
N_JOBS = args.n_jobs

start_time = time.perf_counter()


# ============================================================
# 2. GENERAL CONFIG
# ============================================================

CSV_FILE = "data/dataset_zohreh.csv"
MAT_FILE = "data/BCT_features_perNode.mat"

RANDOM_STATE = 42

# Standard CV
TEST_SIZE = 0.20
STANDARD_CV_SPLITS = 5

# Nested CV
OUTER_SPLITS = 5
INNER_SPLITS = 5

USE_CLASS_WEIGHTS = True
NUM_BANDS = 3
NUM_METRICS = 6
NUM_NODES = 100

band_labels = [
    "0.04-0.08Hz",
    "0.02-0.04Hz",
    "0.01-0.02Hz",
]

SAVE_PATH = f"classification_results_graph_nodal_by_metric_{CV_TYPE}.json"
MODEL_DIR = Path(f"saved_models/graph_nodal_by_metric_{CV_TYPE}")
IMPORTANCE_DIR = Path(f"feature_importance/graph_nodal_by_metric_{CV_TYPE}")

if CV_TYPE == "standard":
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

if CV_TYPE == "nested":
    IMPORTANCE_DIR.mkdir(parents=True, exist_ok=True)

print("\n" + "=" * 72)
print("NODAL GRAPH CLASSIFICATION - EACH METRIC CLASSIFIED SEPARATELY")
print(f"CV TYPE : {CV_TYPE}")
print(f"OUTPUT  : {SAVE_PATH}")
print("=" * 72)

# ============================================================
# 4. LOAD LABELS
# ============================================================

df = pd.read_csv(CSV_FILE)

label_map = {
    "CN": 0,
    "MCI": 1,
    "Dementia": 1,
}

y = df["DX"].map(label_map).to_numpy(dtype=int)
print(f'\nSubjects : {len(y)} | CN(0): {sum(y==0)} | MCI+Dem(1): {sum(y==1)}')


# ============================================================
# 5. LOAD MATLAB v7.3 FILES
# ============================================================


def load_nodal_data(fname):
    """
    MATLAB arrays are read by h5py with reversed dimension order,
    therefore all axes are reversed after loading.

    Expected final shape:
        subjects x bands x metrics x nodes
        (284, 3, 6, 100)
    """

    with h5py.File(fname, "r") as f:
        mag = np.array(f["local_mag"])
        phase = np.array(f["local_phase"])

    mag = mag.transpose(np.arange(mag.ndim)[::-1])
    phase = phase.transpose(np.arange(phase.ndim)[::-1])

    return {"mag": mag.astype(np.float32), "phase": phase.astype(np.float32)}

print("\nLoading nodal graph features...")
vectors = load_nodal_data(MAT_FILE)

for key, X in vectors.items():
    print(f"  {key}: {X.shape}")


# ============================================================
# 7. CONSISTENCY CHECKS
# ============================================================

expected_shape = (len(y), NUM_BANDS, NUM_METRICS, NUM_NODES,)

for key, X in vectors.items():
    if X.shape != expected_shape:
        raise ValueError(f"{key}: unexpected shape {X.shape}. Expected {expected_shape}.")
    if not np.isfinite(X).all():
        raise ValueError(f"NaN or inf values found in {key}.")

print(f"\nConfirmed dimensions: {len(y)} subjects x {NUM_BANDS} bands x {NUM_METRICS} metrics x {NUM_NODES} nodes")

# ============================================================
# 8. METRICS
# ============================================================

def specificity_score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


scoring = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "specificity": make_scorer(specificity_score),
    "f1": make_scorer(f1_score, zero_division=0),
}


def calculate_metrics(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


# ============================================================
# 9. MLP ARCHITECTURE BASED ON FEATURE COUNT
# ============================================================

def get_hidden_sizes(n_features):
    if n_features <= 10:
        return [(4,), (8,), (16,), (8, 4)]
    elif n_features <= 50:
        return [(8,), (16,), (32,), (16, 8)]
    else:
        return [(16,), (32,), (64,), (32, 16)]


# ============================================================
# 10. MODELS
# ============================================================

def get_models(scale_pos_weight, n_features):
    class_weight = "balanced" if USE_CLASS_WEIGHTS else None
    xgb_weight = scale_pos_weight if USE_CLASS_WEIGHTS else 1.0
    hidden_sizes = get_hidden_sizes(n_features)

    models = {
        'LogReg': (
            LogisticRegression(max_iter=2500, class_weight=class_weight),
            {'model__C': [0.001, 0.01, 0.1, 1, 10, 100],
            'model__penalty': ['l1', 'l2'],
            'model__solver': ['liblinear']}
        ),
        'SVM': (
            SVC(class_weight=class_weight),
            [
                {'model__C': [0.01, 0.1, 1, 10, 100],
                'model__kernel': ['linear']},
                {'model__C': [0.01, 0.1, 1, 10],
                'model__kernel': ['rbf'],
                'model__gamma': ['scale']}
            ] 
        ),
        'RandomForest': (
            RandomForestClassifier(random_state=RANDOM_STATE, class_weight=class_weight, n_jobs=N_JOBS),
            {'model__n_estimators': [100, 300],
            'model__max_depth': [5, 10, 20],
            'model__min_samples_split': [2, 5, 10],
            'model__max_features': ['sqrt', 'log2']}
        ),
        'XGBoost': (
            XGBClassifier(eval_metric='logloss', scale_pos_weight=xgb_weight, random_state=RANDOM_STATE),
            {'model__n_estimators': [100, 200],
            'model__max_depth': [3, 5, 7],
            'model__learning_rate': [0.01, 0.05, 0.1],
            'model__subsample': [0.7, 0.8]}
        ),
        'MLP': (
            MLPClassifier(max_iter=1000, max_fun=10000, random_state=RANDOM_STATE),
            [
                {'model__solver': ['adam'],
                'model__hidden_layer_sizes': hidden_sizes,
                'model__activation': ['relu'],
                'model__alpha': [0.001, 0.01, 0.1],
                'model__learning_rate_init': [0.0001, 0.001],
                'model__batch_size': [16, 32]
                },
                {'model__solver': ['lbfgs'],
                'model__hidden_layer_sizes': hidden_sizes,
                'model__activation': ['relu'],
                'model__alpha': [0.001, 0.01, 0.1]
                }
            ] 
            # {
            #     'model__solver': ['adam', 'lbfgs'],
            #     'model__hidden_layer_sizes': hidden_sizes,
            #     'model__activation': ['relu'],
            #     'model__alpha': [0.001, 0.01, 0.1],
            #     'model__learning_rate_init': [0.0001, 0.001],
            #     'model__batch_size': [16, 32],
            # }
        ),
    }

    return models


# ============================================================
# 11. PIPELINE
# ============================================================

def make_pipeline(model, model_name):
    # Tree-based models do not require scaling.
    if model_name in ["RandomForest", "XGBoost"]:
        return Pipeline([("model", model)])

    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", model),
    ])


# ============================================================
# 12. HELPERS
# ============================================================

def clean_best_params(best_params):
    return {
        key.replace("model__", ""): value
        for key, value in best_params.items()
    }

def get_cv_metric(grid_search, best_idx, metric):
    mean = grid_search.cv_results_[f"mean_test_{metric}"][best_idx]
    std = grid_search.cv_results_[f"std_test_{metric}"][best_idx]
    return float(mean), float(std)

def get_mlp_n_iter(grid_search, model_name):
    if model_name != "MLP":
        return None
    return int(grid_search.best_estimator_.named_steps["model"].n_iter_)

def save_standard_model(estimator, data_key, band, model_name,):

    model_path = (MODEL_DIR/f"{data_key}_band{band + 1}_{model_name}.joblib")
    joblib.dump(estimator, model_path, compress=3)

    return str(model_path)

def compute_feature_importance(estimator, model_name,):

    model = estimator.named_steps["model"]

    # Logistic Regression: absolute value of the coefficients
    if model_name == "LogReg":
        importance = np.mean(np.abs(model.coef_), axis=0)
        return (importance.astype(np.float32), "absolute_coefficient")

    # Random Forest and XGBoost
    if model_name in ["RandomForest", "XGBoost"]:
        importance = model.feature_importances_
        return (np.asarray(importance, dtype=np.float32), "feature_importance")

    return None, None

def save_nested_importances(
    importances,
    method,
    data_key,
    band,
    model_name,
):
    """
    Save nested-CV native feature importances.
    importances:
        list with one vector for each outer fold

    saved arrays:
        fold_importance : outer_folds x n_features
        mean_importance : n_features
        std_importance  : n_features
    """

    importance_matrix = (np.vstack(importances).astype(np.float32))
    mean_importance = (np.mean(importance_matrix, axis=0))
    std_importance = (np.std(importance_matrix, axis=0, ddof=1))
    path = (IMPORTANCE_DIR/f"{data_key}_band{band + 1}_{model_name}_importance.npz")

    np.savez_compressed(path,
        fold_importance=importance_matrix,
        mean_importance=mean_importance,
        std_importance=std_importance,
        method=np.array(method),
    )

    return str(path)

def save_results(results):
    with open(SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

# ============================================================
# 13. STANDARD CV
# ============================================================

def run_standard_cv():
    print("\n" + "=" * 70)
    print("STANDARD CV MODE")
    print("=" * 70)

    subject_indices = np.arange(len(y))

    train_idx, test_idx = train_test_split(
        subject_indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    y_train = y[train_idx]
    y_test = y[test_idx]

    print(f"\nTrain: {len(train_idx)} subjects | CN={np.sum(y_train == 0)}, Patient={np.sum(y_train == 1)}")
    print(f"Test: {len(test_idx)} subjects | CN={np.sum(y_test == 0)}, Patient={np.sum(y_test == 1)}")

    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)

    cv = StratifiedKFold(
        n_splits=STANDARD_CV_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = {}

    for data_key in ["mag", "phase"]:
        results[data_key] = {}
        vec = vectors[data_key]

        print("\n" + "=" * 70)
        print(f"DATA TYPE: {data_key}")
        print("=" * 70)

        for band in range(NUM_BANDS):
            band_key = str(band)
            results[data_key][band_key] = {}

            print(f"\nBand {band + 1}/{NUM_BANDS}: {band_labels[band]}")

            for metric_idx in range(NUM_METRICS):

                # One nodal metric at a time:
                # subjects x 100 nodes
                X = vec[:, band, metric_idx, :]
                n_features = X.shape[1]

                metric_key = f"metric_{metric_idx + 1}"
                results[data_key][band_key][metric_key] = {}

                X_train = X[train_idx]
                X_test = X[test_idx]

                print("\n" + "-" * 70 + f"Metric {metric_idx + 1}/{NUM_METRICS} | node features={n_features}" + "-" * 70)

                models = get_models(scale_pos_weight, n_features)

                for model_name, (model, param_grid) in models.items():
                    model_start = time.perf_counter()

                    n_configs = len(list(ParameterGrid(param_grid)))
                    print(f"\n  Starting {model_name}: {n_configs} configurations x {STANDARD_CV_SPLITS} folds = {n_configs * STANDARD_CV_SPLITS} CV fits", flush=True)

                    pipeline = make_pipeline(model, model_name)
                    grid_search = GridSearchCV(
                        estimator=pipeline,
                        param_grid=param_grid,
                        cv=cv,
                        scoring=scoring,
                        refit="balanced_accuracy",
                        n_jobs=N_JOBS,
                        return_train_score=False
                    )

                    grid_search.fit(X_train, y_train)
                    best_idx = grid_search.best_index_

                    acc_m, acc_s = get_cv_metric(grid_search, best_idx, "accuracy")
                    bal_m, bal_s = get_cv_metric(grid_search, best_idx, "balanced_accuracy")
                    prec_m, prec_s = get_cv_metric(grid_search, best_idx, "precision")
                    rec_m, rec_s = get_cv_metric(grid_search, best_idx, "recall")
                    spec_m, spec_s = get_cv_metric(grid_search, best_idx, "specificity")
                    f1_m, f1_s = get_cv_metric(grid_search, best_idx, "f1")

                    y_pred = grid_search.predict(X_test)
                    test_metrics = calculate_metrics(y_test, y_pred)
                    mlp_n_iter = get_mlp_n_iter(grid_search, model_name)

                    model_path = save_standard_model(grid_search.best_estimator_, 
                                                    data_key, band, model_name)

                    model_result = {
                        "metric_index": int(metric_idx + 1),
                        "n_features": int(n_features),
                        "best_params": clean_best_params(grid_search.best_params_),
                        "model_path": model_path,
                        "cv_accuracy_mean": acc_m, "cv_accuracy_std": acc_s,
                        "cv_balanced_accuracy_mean": bal_m, "cv_balanced_accuracy_std": bal_s,
                        "cv_precision_mean": prec_m, "cv_precision_std": prec_s,
                        "cv_recall_mean": rec_m, "cv_recall_std": rec_s,
                        "cv_specificity_mean": spec_m, "cv_specificity_std": spec_s,
                        "cv_f1_mean": f1_m, "cv_f1_std": f1_s,
                        "test_accuracy": test_metrics["accuracy"],
                        "test_balanced_accuracy": test_metrics["balanced_accuracy"],
                        "test_precision": test_metrics["precision"],
                        "test_recall": test_metrics["recall"],
                        "test_specificity": test_metrics["specificity"],
                        "test_f1": test_metrics["f1"],
                        "band_label": band_labels[band],
                    }

                    if model_name == "MLP":
                        model_result["best_n_iter"] = mlp_n_iter

                    results[data_key][band_key][metric_key][model_name] = model_result

                    elapsed = time.perf_counter() - model_start

                    print(f"  {model_name:13s} | CV BalAcc={bal_m:.3f}±{bal_s:.3f} | "
                        f"Test BalAcc={test_metrics['balanced_accuracy']:.3f} | "
                        f"Time={elapsed / 60:.1f} min"
                    )

                # Save after every metric
                save_results(results)
                print(f"\nSaved: {SAVE_PATH}")

    return results


# ============================================================
# 14. NESTED CV
# ============================================================

def run_nested_cv():
    print("\n" + "=" * 70)
    print("NESTED CV MODE")
    print(f"Outer folds: {OUTER_SPLITS} | Inner folds: {INNER_SPLITS}")
    print("=" * 70)

    outer_cv = StratifiedKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE + 1,
    )

    results = {}
    model_names = ["LogReg", "SVM", "RandomForest", "XGBoost", "MLP"]

    for data_key in ["mag", "phase"]:
        results[data_key] = {}
        vec = vectors[data_key]

        print("\n" + "=" * 70)
        print(f"DATA TYPE: {data_key}")
        print("=" * 70)

        for band in range(NUM_BANDS):
            band_key = str(band)
            results[data_key][band_key] = {}

            print(
                f"\nBand {band + 1}/{NUM_BANDS}: "
                f"{band_labels[band]}"
            )

            for metric_idx in range(NUM_METRICS):

                X = vec[:, band, metric_idx, :]
                n_features = X.shape[1]

                metric_key = f"metric_{metric_idx + 1}"
                results[data_key][band_key][metric_key] = {}

                print("\n" + "-" * 70)
                print(f"Metric {metric_idx + 1}/{NUM_METRICS} | node features={n_features}")
                print("-" * 70)

                for model_name in model_names:
                    model_start = time.perf_counter()
                    print(f"\n  Model: {model_name}")

                    fold_results = []
                    oof_predictions = np.full(len(y), -1, dtype=int)
                    # For models with native feature importance
                    fold_importances = []
                    importance_method = None

                    for outer_fold, (outer_train_idx, outer_test_idx) in enumerate(
                        outer_cv.split(X, y), start=1):
                        fold_start = time.perf_counter()

                        X_outer_train = X[outer_train_idx]
                        X_outer_test = X[outer_test_idx]
                        y_outer_train = y[outer_train_idx]
                        y_outer_test = y[outer_test_idx]

                        scale_pos_weight = (
                            np.sum(y_outer_train == 0) / np.sum(y_outer_train == 1)
                        )

                        models = get_models(scale_pos_weight, n_features)
                        model, param_grid = models[model_name]
                        pipeline = make_pipeline(model, model_name)

                        grid_search = GridSearchCV(
                            estimator=pipeline,
                            param_grid=param_grid,
                            cv=inner_cv,
                            scoring=scoring,
                            refit="balanced_accuracy",
                            n_jobs=N_JOBS,
                            return_train_score=False,
                        )

                        grid_search.fit(X_outer_train, y_outer_train)
                        y_pred = grid_search.predict(X_outer_test)
                        oof_predictions[outer_test_idx] = y_pred

                        fold_metrics = calculate_metrics(y_outer_test, y_pred)
                        mlp_n_iter = get_mlp_n_iter(grid_search, model_name)

                        importance, method = compute_feature_importance(grid_search.best_estimator_, model_name)
                        if importance is not None:
                            fold_importances.append(importance)
                            importance_method = (method)

                        fold_result = {
                            "outer_fold": int(outer_fold),
                            "n_train": int(len(outer_train_idx)),
                            "n_test": int(len(outer_test_idx)),
                            "n_features": int(n_features),
                            "best_params": clean_best_params(grid_search.best_params_),
                            "inner_best_balanced_accuracy": float(grid_search.best_score_),
                            **fold_metrics,
                        }

                        if model_name == "MLP":
                            fold_result["n_iter"] = mlp_n_iter

                        fold_results.append(fold_result)
                        fold_elapsed = time.perf_counter() - fold_start

                        print(
                            f"    Outer fold {outer_fold}/{OUTER_SPLITS} | "
                            f"BalAcc={fold_metrics['balanced_accuracy']:.3f} | "
                            f"Acc={fold_metrics['accuracy']:.3f} | "
                            f"Recall={fold_metrics['recall']:.3f} | "
                            f"Spec={fold_metrics['specificity']:.3f} | "
                            f"Time={fold_elapsed / 60:.1f} min"
                        )

                    metric_names = [
                        "accuracy",
                        "balanced_accuracy",
                        "precision",
                        "recall",
                        "specificity",
                        "f1",
                    ]

                    summary = {}

                    for metric in metric_names:
                        values = np.array([fold[metric] for fold in fold_results], dtype=float)
                        summary[f"nested_{metric}_mean"] = float(np.mean(values))
                        summary[f"nested_{metric}_std"] = float(np.std(values, ddof=1))

                    if np.any(oof_predictions == -1):
                        raise RuntimeError("Some subjects did not receive an outer-fold prediction.")

                    oof_metrics = calculate_metrics(y, oof_predictions)

                    model_result = {
                        "metric_index": int(metric_idx + 1),
                        "n_features": int(n_features),
                        "band_label": band_labels[band],
                        "outer_splits": OUTER_SPLITS,
                        "inner_splits": INNER_SPLITS,
                        **summary,
                        "oof_accuracy": oof_metrics["accuracy"],
                        "oof_balanced_accuracy": oof_metrics["balanced_accuracy"],
                        "oof_precision": oof_metrics["precision"],
                        "oof_recall": oof_metrics["recall"],
                        "oof_specificity": oof_metrics["specificity"],
                        "oof_f1": oof_metrics["f1"],
                        "outer_folds": fold_results,
                    }

                    if fold_importances:
                        importance_path = save_nested_importances(
                                fold_importances, importance_method,
                                data_key, band, metric_idx, model_name)
                        model_result["feature_importance_path"] = importance_path
                        model_result["feature_importance_method"] = importance_method 

                    results[data_key][band_key][metric_key][model_name] = model_result

                    model_elapsed = time.perf_counter() - model_start

                    print(
                        f"\n  {model_name} SUMMARY | "
                        f"Nested BalAcc="
                        f"{summary['nested_balanced_accuracy_mean']:.3f}±"
                        f"{summary['nested_balanced_accuracy_std']:.3f} | "
                        f"Nested Acc="
                        f"{summary['nested_accuracy_mean']:.3f}±"
                        f"{summary['nested_accuracy_std']:.3f}"
                    )
                    print(f"  {model_name} total time: {model_elapsed / 60:.1f} min")

                    save_results(results)
                    print(f"  Saved: {SAVE_PATH}")

    return results


# ============================================================
# 15. RUN
# ============================================================

if CV_TYPE == "standard":
    results = run_standard_cv()
elif CV_TYPE == "nested":
    results = run_nested_cv()
else:
    raise ValueError(f"Unknown CV type: {CV_TYPE}")


# ============================================================
# 16. TOTAL EXECUTION TIME
# ============================================================

elapsed_time = time.perf_counter() - start_time
hours, remainder = divmod(elapsed_time, 3600)
minutes, seconds = divmod(remainder, 60)

print("\n" + "=" * 70)
print("ALL DONE")
print(f"Feature type: graph nodal - separate metrics | CV: {CV_TYPE}")
print(
    f"Total execution time: "
    f"{int(hours):02d}:{int(minutes):02d}:{seconds:05.2f}"
)
print(f"Results saved in: {SAVE_PATH}")

if CV_TYPE == "standard":
    print(f"Models saved in: {MODEL_DIR}")

if CV_TYPE == "nested":
    print(f"Native feature importance saved in: {IMPORTANCE_DIR}")

print("=" * 70)
