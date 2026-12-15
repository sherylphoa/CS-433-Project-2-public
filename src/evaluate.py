"""Evaluation setup and cross-validation splitters. 

Each ecological trait is a table of 0/1 labels, so `evaluate()` trains one
classifier per label (it wraps the model in MultiOutputClassifier). Models that
cannot handle NaN (logistic regression, kNN, SVM) need a Pipeline with a
SimpleImputer first; random forest and HistGradientBoosting accept NaN.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.multioutput import MultiOutputClassifier

from src import SEED

N_SPLITS = 5
SEEDS = (SEED, SEED + 1, SEED + 2)
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULT_COLUMNS = ["model", "dataset", "trait", "cv_type", "feature_set", "metric", "mean", "std"]


# ----------------------------------------------------------------------------- splitting
def stratify_key(y):
    """One class per species for stratified splitting of a multi-label table:
    the species' rarest positive category. Keeps rare categories spread over folds."""
    y = pd.DataFrame(y)
    rare_first = y.sum().sort_values(kind="stable").index
    return y[rare_first].to_numpy().argmax(axis=1)


def get_splits(y, groups, cv="genus", seed=SEED, n_splits=N_SPLITS):
    """List of (train_idx, test_idx) position arrays.

    cv="genus"   StratifiedGroupKFold(shuffle=True), genus as the group: test species
                 come from genera never seen in training
    cv="random"  StratifiedKFold(shuffle=True): close relatives can be on both sides
    """
    key = stratify_key(y)
    dummy = np.zeros(len(key))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # "least populated class has only k members"
        if cv == "genus":
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            return list(splitter.split(dummy, key, np.asarray(groups)))
        if cv == "random":
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            return list(splitter.split(dummy, key))
    raise ValueError('cv must be "genus" or "random"')


# ----------------------------------------------------------------------------- metrics
def scores(y_true, y_pred, y_score=None):
    """Label-averaged scores for one trait (y_true, y_pred: 0/1 arrays, species x labels).

    macro_f1, precision, recall  mean over labels of the positive-class score; a label
                    whose score is undefined in this fold (no true and no predicted
                    positive) is left out
    balanced_accuracy  mean over labels that have both classes in this fold
    pr_auc          only when y_score (continuous scores, same shape) is given: mean
                    average precision over labels that have both classes in this fold.
                    Threshold-free; a random ranking scores the label's prevalence.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    labels = range(y_true.shape[1])
    both = [j for j in labels if len(np.unique(y_true[:, j])) == 2]

    def mean_over_labels(metric):
        v = np.array([metric(y_true[:, j], y_pred[:, j], zero_division=np.nan) for j in labels],
                     dtype=float)
        return float(np.nanmean(v)) if np.isfinite(v).any() else np.nan

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = {"macro_f1": mean_over_labels(f1_score),
               "balanced_accuracy": (float(np.mean([balanced_accuracy_score(y_true[:, j], y_pred[:, j])
                                                    for j in both])) if both else np.nan),
               "precision": mean_over_labels(precision_score),
               "recall": mean_over_labels(recall_score)}
        if y_score is not None:
            y_score = np.asarray(y_score, dtype=float)
            out["pr_auc"] = (float(np.mean([average_precision_score(y_true[:, j], y_score[:, j])
                                            for j in both])) if both else np.nan)
    return out


# ----------------------------------------------------------------------------- fitting
def _positive_scores(estimator, X):
    """Continuous score for the positive class: predict_proba if the model has it,
    otherwise decision_function (e.g. SVC), otherwise the 0/1 prediction."""
    try:
        return np.asarray(estimator.predict_proba(X))[:, 1]
    except (AttributeError, NotImplementedError):
        pass
    try:
        return np.asarray(estimator.decision_function(X), dtype=float)
    except (AttributeError, NotImplementedError):
        return np.asarray(estimator.predict(X), dtype=float)


def _fit_predict_scores(model, X_train, y_train, X_test):
    """Fit one classifier per label; return (pred_test, pred_train, score_test).

    pred_* are 0/1 labels (threshold 0.5 on the probability, the scikit-learn default),
    score_test are continuous scores for PR-AUC. A label that is constant in the
    training fold is predicted as that constant (classifiers such as logistic
    regression cannot be fitted on a single class).
    """
    y_train = np.asarray(y_train)
    varying = np.array([len(np.unique(y_train[:, j])) == 2 for j in range(y_train.shape[1])])
    pred_test = np.tile(y_train[0], (len(X_test), 1))
    pred_train = np.tile(y_train[0], (len(X_train), 1))
    score_test = pred_test.astype(float)
    if varying.any():
        base = model if isinstance(model, MultiOutputClassifier) else MultiOutputClassifier(model)
        fitted = clone(base).fit(X_train, y_train[:, varying])
        pred_test[:, varying] = np.asarray(fitted.predict(X_test)).reshape(len(X_test), -1)
        pred_train[:, varying] = np.asarray(fitted.predict(X_train)).reshape(len(X_train), -1)
        score_test[:, varying] = np.column_stack(
            [_positive_scores(est, X_test) for est in fitted.estimators_])
    return pred_test.astype(int), pred_train.astype(int), score_test


def _fit_predict(model, X_train, y_train, X_test):
    """Fit one classifier per label and return (pred_test, pred_train) as 0/1 labels.
    Same as _fit_predict_scores without the continuous scores (kept for existing code)."""
    pred_test, pred_train, _ = _fit_predict_scores(model, X_train, y_train, X_test)
    return pred_test, pred_train


def evaluate(model, X, y, groups, cv="genus", seeds=SEEDS, n_splits=N_SPLITS,
             return_train=False, return_oof=False):
    """Cross-validate `model` on one label table `y` (one ecological trait).

    cv="genus"   5-fold StratifiedGroupKFold(shuffle=True) with genus as the group,
                 so test species come from genera not seen in training
    cv="random"  5-fold stratified random CV
    Both are repeated with 3 seeds (SEED, SEED + 1, SEED + 2).

    X and groups are aligned to y.index automatically (some species have no label
    for some traits). The model is cloned for every fold and wrapped in
    MultiOutputClassifier (one classifier per label).

    Returns a dict of (mean, std) over all folds and seeds:
        {"macro_f1", "balanced_accuracy", "pr_auc", "precision", "recall"}
    (see scores() for their definitions; labels are predicted with threshold 0.5)
    plus, when asked:
        return_train  "train_macro_f1", "train_balanced_accuracy" (for the
                      overfitting check: compare with the test scores)
        return_oof    "oof": DataFrame of out-of-fold 0/1 predictions for the first
                      seed (for the error analysis; save it in results/private/ only)
    """
    y = pd.DataFrame(y)
    X = X.loc[y.index]
    groups = pd.Series(groups).loc[y.index]
    test, train, oof = [], [], None
    for k, seed in enumerate(seeds):
        pred_all = pd.DataFrame(0, index=y.index, columns=y.columns)
        for tr, te in get_splits(y, groups, cv=cv, seed=seed, n_splits=n_splits):
            p_te, p_tr, s_te = _fit_predict_scores(model, X.iloc[tr], y.iloc[tr], X.iloc[te])
            test.append(scores(y.iloc[te], p_te, s_te))
            if return_train:
                train.append(scores(y.iloc[tr], p_tr))
            pred_all.iloc[te] = p_te
        if k == 0:
            oof = pred_all

    def summary(rows, metric):
        v = np.array([r[metric] for r in rows], dtype=float)
        return float(np.nanmean(v)), float(np.nanstd(v))

    out = {metric: summary(test, metric)
           for metric in ("macro_f1", "balanced_accuracy", "pr_auc", "precision", "recall")}
    if return_train:
        out["train_macro_f1"] = summary(train, "macro_f1")
        out["train_balanced_accuracy"] = summary(train, "balanced_accuracy")
    if return_oof:
        out["oof"] = oof
    return out


# ----------------------------------------------------------------------------- results
def to_rows(result, model, dataset, trait, cv_type, feature_set):
    """Turn an evaluate() result into rows in the team's results format."""
    return [{"model": model, "dataset": dataset, "trait": trait, "cv_type": cv_type,
             "feature_set": feature_set, "metric": metric, "mean": mean, "std": std}
            for metric, value in result.items() if metric != "oof"
            for mean, std in [value]]


def save_results(rows, name):
    """Write rows to results/<name>.csv (columns: RESULT_COLUMNS)."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{name}.csv"
    pd.DataFrame(rows, columns=RESULT_COLUMNS).to_csv(path, index=False)
    return path
