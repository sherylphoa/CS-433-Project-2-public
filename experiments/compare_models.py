"""Run the final Part B model comparisons from the repository root."""

import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# These are small tables, so avoid launching a thread team for each tree fit.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, cpu_count, delayed

from experiments.part_b_diagnostics import write_final_diagnostics
from src.data import DATA_PATH, TRAITS, load_data
from src.evaluate import (
    RESULTS_DIR, SEEDS, _fit_predict, _fit_predict_scores, get_splits, save_results, scores,
)
from src.model_selection import TUNED_GRIDS, label_f1, macro_f1, tune_model
from src.models import get_models


MAIN_MODELS = ("random_forest", "hist_gradient_boosting")
LEARNING_FRACTIONS = (0.25, 0.50, 0.75, 1.0)
TARGETS = (*TRAITS, "habitat_grouped")
METRICS = ("macro_f1", "balanced_accuracy", "pr_auc", "precision", "recall")


def summarize(values):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    return (finite.mean(), finite.std()) if len(finite) else (np.nan, np.nan)


def evaluate_folds(name, X, y, groups, cv, *, diagnostics=False, learning=False):
    """Use shared splits and fitting, with optional tuning inside each outer fold."""
    X, groups = X.loc[y.index], groups.loc[y.index]
    family = name.removesuffix("_tuned")
    grid = TUNED_GRIDS[family] if name.endswith("_tuned") else None
    records, predictions, curves = [], [], []
    for seed in SEEDS:
        base = get_models(seed)[family]
        for fold, (train, test) in enumerate(get_splits(y, groups, cv, seed), start=1):
            X_train, y_train = X.iloc[train], y.iloc[train]
            X_test, y_test = X.iloc[test], y.iloc[test]
            model, params = base, {}
            if grid:
                model, params = tune_model(
                    base, grid, X_train, y_train, groups.iloc[train], cv, seed
                )
            predicted, fitted, continuous = _fit_predict_scores(model, X_train, y_train, X_test)
            record = {
                "seed": seed, "fold": fold, "params": params,
                **scores(y_test, predicted, continuous),
            }
            if diagnostics:
                record["train_macro_f1"] = macro_f1(y_train, fitted)
                record["label_f1"] = label_f1(y_test, predicted)
                record["train_minus_validation"] = record["train_macro_f1"] - record["macro_f1"]
                for column, label in enumerate(y.columns):
                    predictions.append(pd.DataFrame({
                        "seed": seed, "fold": fold, "species": y_test.index,
                        "genus": groups.iloc[test].to_numpy(), "label": label,
                        "observed": y_test.iloc[:, column].to_numpy(),
                        "predicted": predicted[:, column],
                        "score": continuous[:, column],
                    }))
            records.append(record)
            if learning:
                order = np.random.default_rng(seed + fold).permutation(len(train))
                for fraction in LEARNING_FRACTIONS:
                    count = min(len(train), max(5, round(fraction * len(train))))
                    if count == len(train):
                        validation_f1 = record["macro_f1"]
                        train_f1 = macro_f1(y_train, fitted)
                    else:
                        subset = order[:count]
                        smaller_X, smaller_y = X_train.iloc[subset], y_train.iloc[subset]
                        smaller_model = base
                        if grid:
                            smaller_model, _ = tune_model(
                                base, grid, smaller_X, smaller_y,
                                groups.iloc[train].iloc[subset], cv, seed
                            )
                        p_test, p_train = _fit_predict(smaller_model, smaller_X, smaller_y, X_test)
                        validation_f1 = macro_f1(y_test, p_test)
                        train_f1 = macro_f1(smaller_y, p_train)
                    curves.append((fraction, count, train_f1, validation_f1))
    return pd.DataFrame(records), predictions, curves


def result_rows(folds, context, metrics=METRICS):
    rows = []
    for metric in metrics:
        mean, std = summarize(folds[metric])
        rows.append({**context, "metric": metric, "mean": mean, "std": std})
    return rows


def context(model, dataset, trait, cv="genus", feature_set="raw"):
    return dict(model=model, dataset=dataset, trait=trait, cv_type=cv, feature_set=feature_set)


def load_comparison_data(dataset):
    X, labels, groups = load_data(dataset)
    _, grouped, _ = load_data(dataset, habitat="grouped", verbose=False)
    return X, {**labels, "habitat_grouped": grouped["habitat"]}, groups


def plot_curves(curves, winners):
    summary = (curves.groupby(["model", "dataset", "trait", "fraction"], as_index=False)
               .agg(training_species=("training_species", "mean"),
                    train_macro_f1=("train_macro_f1", "mean"),
                    validation_macro_f1=("validation_macro_f1", "mean")))
    summary.to_csv(RESULTS_DIR / "learning_curve.csv", index=False)
    fig, axes = plt.subplots(2, len(TRAITS), figsize=(15, 7), sharey=True)
    for row, (dataset, model) in enumerate(winners.items()):
        for col, trait in enumerate(TRAITS):
            ax = axes[row, col]
            points = summary.loc[(summary.dataset == dataset) & (summary.trait == trait)]
            for split in ("train", "validation"):
                ax.plot(points.training_species, points[f"{split}_macro_f1"], "o-", label=split)
            ax.set(title=f"{dataset} / {trait}", xlabel="Training species (mean)", ylim=(0, 1))
        axes[row, 0].set_ylabel("Macro-F1")
        axes[row, -1].legend()
    fig.suptitle("Genus-held-out learning curves: " + ", ".join(f"{d}: {m}" for d, m in winners.items()))
    fig.tight_layout()
    path = ROOT / "figures" / "learning_curve.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    raw = {dataset: load_comparison_data(dataset) for dataset in ("ton", "tri")}
    models = [*(f"{name}_tuned" for name in TUNED_GRIDS), *get_models()]
    comparison, per_label, overfit, settings, private = [], [], [], [], []
    raw_scores = {}
    tasks = []
    for dataset, (X, Y, groups) in raw.items():
        for name in models:
            for trait, y in Y.items():
                if not y.empty:
                    tasks.append((dataset, name, trait, X, y, groups))
    print("Running raw genus CV and nested tuning", flush=True)
    # Start the expensive tree grids for both datasets before dispatching cheap fits.
    tuned_trees = {f"{name}_tuned" for name in MAIN_MODELS}
    tasks.sort(key=lambda task: (
        task[1] not in tuned_trees,
        -task[3].shape[0] * task[4].shape[1],
    ))
    evaluated = Parallel(n_jobs=min(10, cpu_count()), verbose=10)(
        delayed(evaluate_folds)(name, X, y, groups, "genus", diagnostics=True)
        for _, name, _, X, y, groups in tasks
    )
    for (dataset, name, trait, _, y, _), (folds, predictions, _) in zip(tasks, evaluated):
        tags = context(name, dataset, trait)
        raw_scores[dataset, name, trait] = folds
        comparison.extend(result_rows(folds, tags))
        for label, values in zip(y.columns, np.stack(folds.label_f1).T):
            mean, std = summarize(values)
            per_label.append({**tags, "label": label, "metric": "f1", "mean": mean, "std": std})
        private.append(pd.concat(predictions, ignore_index=True).assign(**tags))
        if name in MAIN_MODELS or name.endswith("_tuned"):
            overfit.extend(result_rows(
                folds, tags, ("train_macro_f1", "macro_f1", "train_minus_validation")
            ))
        if name.endswith("_tuned"):
            for row in folds.itertuples():
                settings.append({**tags, "seed": row.seed, "fold": row.fold, **row.params})

    save_results(comparison, "model_comparison")
    table = pd.DataFrame(comparison).query("metric == 'macro_f1'")
    pd.DataFrame(per_label).to_csv(RESULTS_DIR / "model_per_label_f1.csv", index=False)
    pd.DataFrame(settings).to_csv(RESULTS_DIR / "nested_parameters.csv", index=False)
    save_results(overfit, "overfitting")
    private_dir = RESULTS_DIR / "private"
    private_dir.mkdir(exist_ok=True)
    pd.concat(private, ignore_index=True).to_csv(private_dir / "model_oof_predictions.csv", index=False)

    finish_comparison(raw, raw_scores, table)


def finish_comparison(raw, raw_scores, table):
    rankings = (table[table.trait.isin(TRAITS)].groupby(["dataset", "model"], as_index=False)["mean"].mean()
                .sort_values(["dataset", "mean", "model"], ascending=[True, False, True]))
    best = rankings.drop_duplicates("dataset")
    best.to_csv(RESULTS_DIR / "best_models.csv", index=False)
    winners = dict(zip(best.dataset, best.model))
    cv_rows, size_rows, learning_rows = [], [], []
    for dataset, name in winners.items():
        print(f"Follow-up comparisons | {dataset} | {name}", flush=True)
        X, Y, groups = raw[dataset]
        size_X, _, _ = load_data(dataset, size_correct=True, verbose=False)
        for trait, y in Y.items():
            if y.empty:
                continue
            tags = context(name, dataset, trait)
            baseline = raw_scores[dataset, name, trait]
            random, _, _ = evaluate_folds(name, X, y, groups, "random")
            corrected, _, _ = evaluate_folds(name, size_X, y, groups, "genus")
            cv_rows.extend(result_rows(baseline, tags))
            cv_rows.extend(result_rows(random, {**tags, "cv_type": "random"}))
            size_rows.extend(result_rows(baseline, tags))
            size_rows.extend(result_rows(corrected, {**tags, "feature_set": "size_corrected"}))
            metric_columns = ["seed", "fold", *METRICS]
            paired = corrected[metric_columns].merge(
                baseline[metric_columns],
                on=["seed", "fold"], suffixes=("", "_raw"), validate="one_to_one"
            )
            delta = pd.DataFrame({metric: paired[metric] - paired[f"{metric}_raw"]
                                  for metric in METRICS})
            size_rows.extend(result_rows(delta, {**tags, "feature_set": "size_corrected_minus_raw"}))
            if trait not in TRAITS:
                continue
            _, _, curve = evaluate_folds(name, X, y, groups, "genus", learning=True)
            learning_rows.extend({
                **tags, "fraction": fraction, "training_species": n,
                "train_macro_f1": train_f1, "validation_macro_f1": test_f1
            } for fraction, n, train_f1, test_f1 in curve)

    tri_X, tri_Y, tri_groups = raw["tri"]
    ton_X, _, _ = load_data("ton", species=tri_X.index, verbose=False)
    common = [column for column in ton_X if not column.endswith("_absent")]
    missing = set(common) - set(tri_X.columns)
    if missing:
        raise ValueError(f"ton morphology columns missing from tri: {sorted(missing)}")
    tri_common = [column for column in tri_X if column.removesuffix("_absent") in common]
    matched = []
    for dataset, feature_set, features in (
        ("tri", "all_traits", tri_X), ("tri", "common_traits", tri_X[tri_common]),
        ("ton", "common_traits_matched_species", ton_X),
    ):
        for trait, y in tri_Y.items():
            if y.empty:
                continue
            name = winners["tri"]
            if feature_set == "all_traits":
                folds = raw_scores["tri", name, trait]
            else:
                folds, _, _ = evaluate_folds(name, features, y, tri_groups, "genus")
            matched.extend(result_rows(folds, context(name, dataset, trait, feature_set=feature_set)))
    save_results(matched, "matched_traits")
    save_results(cv_rows, "cv_comparison")
    save_results(size_rows, "size_comparison")
    write_final_diagnostics(raw, raw_scores, table, evaluate_folds)
    plot_curves(pd.DataFrame(learning_rows), winners)
    print(best.to_string(index=False))


if __name__ == "__main__":
    if not DATA_PATH.is_file():
        sys.exit(f"Missing private dataset: {DATA_PATH}")
    main()
