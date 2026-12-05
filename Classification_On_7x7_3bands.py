# Classification on the 7x7 NETWORK matrices, 3 bands, CN vs AD.
# Features = LOWER TRIANGLE + DIAGONAL of the 7x7 matrix = 28 values.
#
# FIXES:
#   1. All executable code moved under `if __name__ == "__main__":`.
#      Without this, joblib's Windows workers (spawned by n_jobs=-1)
#      re-import and re-run this whole script, including its own
#      GridSearchCV(n_jobs=-1) calls -> runaway process/memory growth
#      -> TerminatedWorkerError. 
#   2. RandomForest / XGBoost / MLP grids were combinatorially too big
#      for GridSearchCV (XGBoost alone = 512,000 combos x 10 folds =
#      5.1M fits). Switched those three to RandomizedSearchCV with a
#      capped n_iter. LogReg/SVM grids are small enough to keep exhaustive.
#   3. n_jobs=1 set explicitly on RandomForest/XGBoost so they don't
#      spawn their own threads underneath the search's n_jobs (nested
#      parallelism was also inflating memory use).
#   4. Resume support: results are loaded from SAVE_PATH if it exists,
#      already-finished (data_key, band, model) combos are skipped, and
#      progress is saved after EVERY model (not just every band). If the
#      script crashes again, just rerun it -- it picks up where it left off.


# 1. IMPORTS

import numpy  as np
import pandas as pd
import h5py
import json
import os
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model    import LogisticRegression
from sklearn.svm             import SVC
from sklearn.ensemble        import RandomForestClassifier
from sklearn.neural_network  import MLPClassifier
from xgboost                 import XGBClassifier

from sklearn.model_selection import (train_test_split,
                                     StratifiedKFold,
                                     GridSearchCV,
                                     RandomizedSearchCV)

from sklearn.metrics         import (accuracy_score,
                                     precision_score,
                                     recall_score,
                                     f1_score,
                                     confusion_matrix,
                                     make_scorer)

from sklearn.preprocessing   import StandardScaler

print('All imports done!')


def load_mat_v73(fname, var_name):
    """
    Loads a MATLAB v7.3 .mat file using h5py.
    Transposes because h5py reads MATLAB arrays backwards.
    """
    with h5py.File(fname, 'r') as f:
        matrix = np.array(f[var_name])
        matrix = matrix.transpose(np.arange(matrix.ndim)[::-1])
    return matrix


def vectorize_lower_triangle(matrix_4d):
    """
    Extracts the LOWER triangle INCLUDING the diagonal from each
    7x7 network matrix  ->  7 + 21 = 28 features per matrix.
    """
    num_subjects, n_bands, N, _ = matrix_4d.shape

    k = 0                      # k=0 -> include the diagonal

    print(f'  Matrix size : {N}*{N}')
    print(f'  Diagonal    : included (k=0)')

    idx          = np.tril_indices(N, k=k)
    num_features = len(idx[0])
    print(f'  Features    : {num_features} per band')

    vectors = np.zeros(
        (num_subjects, n_bands, num_features),
        dtype=np.float32
    )

    for subj in range(num_subjects):
        for band in range(n_bands):
            M = matrix_4d[subj, band, :, :].copy()
            vectors[subj, band, :] = M[idx]

    return vectors


def specificity_score(y_true, y_pred):
    """
    Specificity = TN / (TN + FP)
    How well the model identifies CN (healthy) subjects.
    Not built-in to sklearn -> must define manually.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return tn / (tn + fp) if (tn + fp) > 0 else 0.0


def main():

    # 2. LOAD LABELS

    df          = pd.read_csv('dataset_zohreh.csv')
    df['label'] = df['DX'].apply(lambda x: 0 if x == 'CN' else 1)
    y           = df['label'].values

    print(f'\nSubjects  : {len(y)}')
    print(f'CN  (0)   : {sum(y == 0)}')
    print(f'MCI (1)   : {sum(y == 1)}')


    # 3. LOAD .MAT FILES  (3-band 7x7 only)

    key_names = {
        'mag_7':   'pearson_magnitude_7x7',
        'phase_7': 'pearson_phase_7x7',
    }

    data_files = {
        'mag_7':   'pearson_magnitude_7x7_3.mat',
        'phase_7': 'pearson_phase_7x7_3.mat',
    }

    print('\nLoading .mat files...')
    data = {}
    for key, fname in data_files.items():
        data[key] = load_mat_v73(fname, key_names[key])
        print(f'  Loaded {key}: {data[key].shape}')   # expect (284, 3, 7, 7)

    # Number of bands (= 3) and their labels
    num_bands   = data['mag_7'].shape[1]
    band_labels = ['0.04-0.08Hz', '0.02-0.04Hz', '0.01-0.02Hz']

    print(f'\nNumber of bands : {num_bands}')


    # 4. VECTORIZE LOWER TRIANGLE + DIAGONAL (28 features)

    print('\nVectorizing matrices...')
    vectors = {}
    for key, mat in data.items():
        print(f'\nVectorizing {key}...')
        vectors[key] = vectorize_lower_triangle(mat)
        print(f'  Output shape: {vectors[key].shape}')


    # 5. MULTI-METRIC SCORING

    scoring = {
        'accuracy':    'accuracy',
        'precision':   make_scorer(precision_score,    zero_division=0),
        'recall':      make_scorer(recall_score,        zero_division=0),
        'f1':          make_scorer(f1_score,            zero_division=0),
        'specificity': make_scorer(specificity_score),
    }


    # 6. CLASS IMBALANCE WEIGHT

    scale_pos_weight = np.sum(y == 0) / np.sum(y == 1)
    print(f'\nClass weight ratio (CN/MCI) = {scale_pos_weight:.3f}')
    print(f'-> XGBoost will treat each MCI subject as {scale_pos_weight:.2f} subjects')


    # 7. MODELS AND HYPERPARAMETER GRIDS
    # Each entry: (estimator, param_grid, n_iter)
    # n_iter = None  -> exhaustive GridSearchCV (grid is small enough)
    # n_iter = <int> -> RandomizedSearchCV sampling that many combos

    models = {

        'LogReg': (
            LogisticRegression(max_iter=5000),
            {
                'C':             [0.001, 0.01, 0.1, 1, 10, 100],
                'penalty':       ['l1', 'l2'],
                'solver':        ['liblinear'],
                'tol':           [1e-4, 1e-3, 1e-2],
                'fit_intercept': [True, False],
            },
            None,
        ),

        'SVM': (
            SVC(),
            {
                'C':      [0.01, 0.1, 1, 10, 100],
                'kernel': ['rbf', 'linear', 'poly'],
                'gamma':  ['scale', 'auto', 0.001, 0.01, 0.1],
                'degree': [2, 3, 4],
                'tol':    [1e-4, 1e-3, 1e-2],
            },
            None,
        ),

        'RandomForest': (
            RandomForestClassifier(random_state=42, n_jobs=1),
            {
                'n_estimators':      [100, 200, 300, 500],
                'max_depth':         [5, 10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf':  [1, 2, 4],
                'max_features':      ['sqrt', 'log2'],
                'criterion':         ['gini', 'entropy'],
                'bootstrap':         [True, False],
            },
            200,   # was 1,152 exhaustive combos -> sample 200
        ),

        'XGBoost': (
            XGBClassifier(eval_metric='logloss',
                          scale_pos_weight=scale_pos_weight,
                          random_state=42,
                          n_jobs=1),
            {
                'n_estimators':     [100, 200, 300, 500],
                'max_depth':        [3, 5, 7, 9],
                'learning_rate':    [0.01, 0.05, 0.1, 0.3],
                'subsample':        [0.6, 0.7, 0.8, 0.9, 1.0],
                'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
                'gamma':            [0, 0.01, 0.1, 0.5, 1.0],
                'min_child_weight': [1, 3, 5, 7],
                'reg_alpha':        [0, 0.01, 0.1, 1],
                'reg_lambda':       [0.1, 1, 5, 10],
            },
            200,   # was 512,000 exhaustive combos -> sample 200
        ),

        'MLP': (
            MLPClassifier(max_iter=2000, random_state=42),
            {
                'hidden_layer_sizes': [(50,), (100,), (200,),
                                       (50,50), (100,50),
                                       (100,100), (50,50,50)],
                'activation':         ['relu', 'tanh', 'logistic'],
                'solver':             ['adam', 'sgd'],
                'alpha':              [0.0001, 0.001, 0.01, 0.1],
                'learning_rate':      ['constant', 'adaptive'],
                'learning_rate_init': [0.0001, 0.001, 0.01],
                'batch_size':         ['auto', 32, 64],
            },
            200,   # was 3,024 exhaustive combos -> sample 200
        ),
    }

    print('\nModels defined:')
    for name in models:
        print(f'  {name}')


    # 8. CLASSIFICATION  (resumable)

    SAVE_PATH = 'classification_results_7x7_3band.json'

    if os.path.exists(SAVE_PATH):
        with open(SAVE_PATH, 'r') as f:
            results = json.load(f)
        print(f'\nFound existing {SAVE_PATH} -> resuming, already-finished combos will be skipped')
    else:
        results = {}

    cv = StratifiedKFold(
        n_splits=10,
        shuffle=True,
        random_state=42
    )

    # For a quick test set bands_to_run = 1. For the full run set = num_bands.
    data_order   = ['mag_7', 'phase_7']       # 7x7 networks, mag and phase
    bands_to_run = num_bands                  # = 3 (all bands)

    for data_key in data_order:
        vec = vectors[data_key]
        results.setdefault(data_key, {})

        print(f'\n{"="*60}')
        print(f'  Data type : {data_key}')
        print(f'{"="*60}')

        for band in range(bands_to_run):
            band_key = str(band)
            results[data_key].setdefault(band_key, {})

            print(f'\n  Band {band+1}/{bands_to_run}  |  {band_labels[band]}')
            print(f'  {"-"*40}')

            # Extract features for this band
            X = vec[:, band, :]

            # No PCA: the 7x7 matrices already give only 28 features.

            # Train/Test Split (80/20, stratified)
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size    = 0.2,
                random_state = 42,
                stratify     = y
            )

            # StandardScaler (fit on TRAIN only)
            scaler  = StandardScaler()
            X_train = scaler.fit_transform(X_train)
            X_test  = scaler.transform(X_test)

            for model_name, (model, param_grid, n_iter) in models.items():

                # --- RESUME: skip combos already saved from a previous run ---
                if model_name in results[data_key][band_key]:
                    print(f'    {model_name:15s} already done -> skipping')
                    continue

                try:
                    if n_iter is None:
                        search = GridSearchCV(
                            model,
                            param_grid,
                            cv      = cv,
                            scoring = scoring,
                            refit   = 'f1',
                            n_jobs  = 4,      # not -1: avoid oversubscribing memory
                        )
                    else:
                        search = RandomizedSearchCV(
                            model,
                            param_grid,
                            n_iter       = n_iter,
                            cv           = cv,
                            scoring      = scoring,
                            refit        = 'f1',
                            n_jobs       = 4,  # not -1
                            random_state = 42,
                        )
                    search.fit(X_train, y_train)

                except Exception as e:
                    print(f'    {model_name:15s} FAILED: {e}')
                    print(f'    -> skipping for now, rerun the script to retry just this one')
                    continue

                best_idx = search.best_index_

                cv_acc_mean  = search.cv_results_['mean_test_accuracy'][best_idx]
                cv_acc_std   = search.cv_results_['std_test_accuracy'][best_idx]

                cv_prec_mean = search.cv_results_['mean_test_precision'][best_idx]
                cv_prec_std  = search.cv_results_['std_test_precision'][best_idx]

                cv_rec_mean  = search.cv_results_['mean_test_recall'][best_idx]
                cv_rec_std   = search.cv_results_['std_test_recall'][best_idx]

                cv_spec_mean = search.cv_results_['mean_test_specificity'][best_idx]
                cv_spec_std  = search.cv_results_['std_test_specificity'][best_idx]

                cv_f1_mean   = search.cv_results_['mean_test_f1'][best_idx]
                cv_f1_std    = search.cv_results_['std_test_f1'][best_idx]

                best_model = search.best_estimator_
                y_pred     = best_model.predict(X_test)

                test_acc  = accuracy_score(y_test, y_pred)
                test_prec = precision_score(y_test, y_pred, zero_division=0)
                test_rec  = recall_score(y_test, y_pred,    zero_division=0)
                test_f1   = f1_score(y_test, y_pred,        zero_division=0)

                tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
                test_spec      = tn / (tn + fp) if (tn + fp) > 0 else 0.0

                results[data_key][band_key][model_name] = {

                    'best_params':         search.best_params_,

                    'cv_accuracy_mean':    float(cv_acc_mean),
                    'cv_accuracy_std':     float(cv_acc_std),
                    'cv_precision_mean':   float(cv_prec_mean),
                    'cv_precision_std':    float(cv_prec_std),
                    'cv_recall_mean':      float(cv_rec_mean),
                    'cv_recall_std':       float(cv_rec_std),
                    'cv_specificity_mean': float(cv_spec_mean),
                    'cv_specificity_std':  float(cv_spec_std),
                    'cv_f1_mean':          float(cv_f1_mean),
                    'cv_f1_std':           float(cv_f1_std),

                    'test_accuracy':       float(test_acc),
                    'test_precision':      float(test_prec),
                    'test_recall':         float(test_rec),
                    'test_specificity':    float(test_spec),
                    'test_f1':             float(test_f1),

                    'band_label':          band_labels[band],
                }

                print(f'    {model_name:15s} '
                      f'CV_Acc={cv_acc_mean:.3f}+/-{cv_acc_std:.3f} | '
                      f'CV_F1={cv_f1_mean:.3f}+/-{cv_f1_std:.3f} | '
                      f'Test_Acc={test_acc:.3f} | '
                      f'Test_Prec={test_prec:.3f} | '
                      f'Test_Rec={test_rec:.3f} | '
                      f'Test_Spec={test_spec:.3f} | '
                      f'Test_F1={test_f1:.3f}')

                # --- SAVE after every model, not just every band ---
                with open(SAVE_PATH, 'w') as f:
                    json.dump(results, f, indent=2)
                print(f'    -> progress saved')

    print('\n' + '='*60)
    print('  All done! ')
    print('='*60)


if __name__ == '__main__':
    main()