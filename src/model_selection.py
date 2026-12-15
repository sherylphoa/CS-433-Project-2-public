"""Nested model selection and label-wise scoring for Part B."""

from itertools import product

import numpy as np
from sklearn.base import clone

from src.evaluate import _fit_predict, get_splits, scores as trait_scores


TUNED_GRIDS = {
    "logistic_regression": {
        "logisticregression__C": (1.0, 0.01, 0.1, 10.0, 100.0),
    },
    "random_forest": {
        "randomforestclassifier__max_depth": (None, 5, 10),
        "randomforestclassifier__min_samples_leaf": (1, 3, 5),
    },
    "hist_gradient_boosting": {
        "histgradientboostingclassifier__max_leaf_nodes": (7, 15, 31),
        "histgradientboostingclassifier__min_samples_leaf": (5, 10, 20),
    },
}


def label_f1(y, predictions):
    """Positive-class F1 for each label, including single-label traits."""
    y = np.asarray(y)
    denominator = y.sum(axis=0) + predictions.sum(axis=0)
    return np.divide(
        2 * (y * predictions).sum(axis=0), denominator,
        out=np.full(y.shape[1], np.nan), where=denominator != 0,
    )


def macro_f1(y, predictions):
    labels = label_f1(y, predictions)
    return float(np.nanmean(labels)) if np.isfinite(labels).any() else np.nan


def tune_model(model, grid, X, y, groups, cv, seed):
    """Pick one configuration for all labels using only outer training rows."""
    n_splits = min(3, groups.nunique()) if cv == "genus" else 3
    if n_splits < 2:
        return clone(model), {}
    splits = get_splits(y, groups, cv=cv, seed=seed, n_splits=n_splits)
    best_score, best_params = -np.inf, None
    for values in product(*grid.values()):
        params = dict(zip(grid, values))
        candidate = clone(model).set_params(**params)
        fold_scores = []
        for train, test in splits:
            predicted, _ = _fit_predict(candidate, X.iloc[train], y.iloc[train], X.iloc[test])
            fold_scores.append(macro_f1(y.iloc[test], predicted))
        finite = [score for score in fold_scores if np.isfinite(score)]
        mean = np.mean(finite) if finite else -np.inf
        if best_params is None or mean > best_score:
            best_score, best_params = mean, params
    return clone(model).set_params(**best_params), best_params
