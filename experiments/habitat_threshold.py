"""Compare nested threshold selection with 0.5 on the original habitat labels."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_data
from src.evaluate import RESULTS_DIR, SEEDS, _fit_predict_scores, get_splits, save_results, scores
from src.model_selection import TUNED_GRIDS, macro_f1, tune_model
from src.models import get_models


DEFAULT_THRESHOLD = 0.5
# Prefer 0.5 on ties, then thresholds closest to it.
THRESHOLDS = (DEFAULT_THRESHOLD, 0.4, 0.6, 0.3, 0.7)
MODEL = "logistic_regression"
FEATURE_SET = "size_corrected"


def select_threshold(model, X, y, groups, seed):
    """Choose one threshold for all habitat labels using inner validation folds."""
    validation_scores = {threshold: [] for threshold in THRESHOLDS}
    for train, test in get_splits(y, groups, cv="genus", seed=seed, n_splits=3):
        _, _, probabilities = _fit_predict_scores(model, X.iloc[train], y.iloc[train], X.iloc[test])
        for threshold in THRESHOLDS:
            validation_scores[threshold].append(macro_f1(y.iloc[test], probabilities > threshold))

    def mean_score(threshold):
        values = np.asarray(validation_scores[threshold])
        finite = values[np.isfinite(values)]
        return finite.mean() if finite.size else -np.inf

    return max(THRESHOLDS, key=mean_score)


def evaluate_dataset(dataset):
    X, labels, groups = load_data(dataset, size_correct=True, habitat="fine", verbose=False)
    y = labels["habitat"]
    X, groups = X.loc[y.index], groups.loc[y.index]
    rows = []
    for seed in SEEDS:
        model = get_models(seed)[MODEL]
        for fold, (train, test) in enumerate(get_splits(y, groups, cv="genus", seed=seed), start=1):
            X_train, y_train, groups_train = X.iloc[train], y.iloc[train], groups.iloc[train]
            fitted_config, params = tune_model(
                model, TUNED_GRIDS[MODEL], X_train, y_train, groups_train, "genus", seed
            )
            chosen = select_threshold(fitted_config, X_train, y_train, groups_train, seed)
            fixed, _, probabilities = _fit_predict_scores(fitted_config, X_train, y_train, X.iloc[test])
            tuned = probabilities > chosen
            always_positive = np.ones_like(fixed)
            selected_c = params["logisticregression__C"]
            for variant, threshold, predictions, continuous, c in (
                ("fixed_0.5", DEFAULT_THRESHOLD, fixed, probabilities, selected_c),
                ("nested_threshold", chosen, tuned, probabilities, selected_c),
                ("always_positive", np.nan, always_positive, always_positive, np.nan),
            ):
                metrics = scores(y.iloc[test], predictions, continuous)
                rows.extend(
                    dict(dataset=dataset, seed=seed, fold=fold, variant=variant, threshold=threshold,
                         C=c, metric=metric, value=value)
                    for metric, value in metrics.items()
                )
    return pd.DataFrame(rows)


def main():
    folds = pd.concat([evaluate_dataset(dataset) for dataset in ("ton", "tri")], ignore_index=True)
    paired = folds.pivot(index=["dataset", "seed", "fold", "metric"],
                         columns="variant", values="value")
    paired["nested_minus_fixed"] = paired["nested_threshold"] - paired["fixed_0.5"]
    rows = []
    for (dataset, metric), values in paired.groupby(level=["dataset", "metric"]):
        for variant in paired.columns:
            scores_for_variant = values[variant]
            name = variant if variant == "always_positive" else f"{MODEL}_tuned_{variant}"
            rows.append(dict(model=name, dataset=dataset,
                             trait="habitat", cv_type="genus", feature_set=FEATURE_SET,
                             metric=metric, mean=scores_for_variant.mean(),
                             std=scores_for_variant.std(ddof=0)))
    path = save_results(rows, "habitat_threshold")
    folds.to_csv(RESULTS_DIR / "habitat_threshold_folds.csv", index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"Saved summary to {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
