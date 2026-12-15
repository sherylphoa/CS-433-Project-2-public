"""Paired model comparisons and private error summaries for Part B."""

import numpy as np
import pandas as pd

from src.data import TRAITS, load_data
from src.evaluate import RESULTS_DIR


def write_error_summaries(predictions, private_dir):
    """Count held-out mistakes by label, species and genus across repeats."""
    identity = ["dataset", "model", "feature_set", "trait"]
    errors = predictions.assign(
        false_positive=lambda df: df.predicted.gt(df.observed),
        false_negative=lambda df: df.predicted.lt(df.observed),
        any_error=lambda df: df.predicted.ne(df.observed),
    )
    labels = errors.groupby([*identity, "label"], as_index=False).agg(
        positive_trials=("observed", "sum"),
        trials=("observed", "size"),
        false_positive=("false_positive", "sum"),
        false_negative=("false_negative", "sum"),
    )
    labels["false_negative_rate"] = labels.false_negative / labels.positive_trials.replace(0, np.nan)
    labels["false_positive_rate"] = labels.false_positive / (
        labels.trials - labels.positive_trials
    ).replace(0, np.nan)
    labels.to_csv(private_dir / "errors_by_label.csv", index=False)

    per_repeat = errors.groupby([*identity, "genus", "species", "seed"], as_index=False).agg(
        observed_labels=("observed", "sum"),
        mismatch_rate=("any_error", "mean"),
        any_error=("any_error", "max"),
    )
    eye_status = []
    for dataset in per_repeat.dataset.unique():
        features, _, _ = load_data(dataset, verbose=False)
        absent = features.get("Eye_L_EL_absent", pd.Series(0, index=features.index))
        eye_status.append(absent.rename("eye_absent").rename_axis("species").reset_index()
                          .assign(dataset=dataset))
    per_repeat = per_repeat.merge(pd.concat(eye_status), on=["dataset", "species"],
                                  validate="many_to_one")
    for unit, keys in (
        ("species", [*identity, "genus", "species"]),
        ("genus", [*identity, "genus"]),
        ("label_breadth", [*identity, "observed_labels"]),
        ("eye_status", [*identity, "eye_absent"]),
    ):
        summary = per_repeat.groupby(keys, as_index=False).agg(
            species_count=("species", "nunique"),
            species_runs=("any_error", "size"),
            runs_with_error=("any_error", "sum"),
            mean_label_error_rate=("mismatch_rate", "mean"),
        )
        summary["any_error_rate"] = summary.runs_with_error / summary.species_runs
        summary.sort_values([*identity, "mean_label_error_rate", "species_count"],
                            ascending=[True] * len(identity) + [False, False]).to_csv(
            private_dir / f"errors_by_{unit}.csv", index=False
        )


def improvement_row(dataset, trait, step, folds, reference=None):
    delta_mean = delta_std = np.nan
    values = folds.set_index(["seed", "fold"]).macro_f1
    if reference is not None:
        previous = reference.set_index(["seed", "fold"]).macro_f1
        if not values.index.equals(previous.index):
            raise ValueError("The compared model runs must use the same outer folds")
        delta = values - previous
        delta_mean, delta_std = delta.mean(), delta.std(ddof=0)
    return dict(dataset=dataset, trait=trait, step=step, mean=values.mean(),
                std=values.std(ddof=0), delta_mean=delta_mean, delta_std=delta_std)


def write_final_diagnostics(raw, raw_scores, table, evaluate_folds):
    """Compare nested logistic variants and keep private predictions for error analysis."""
    raw_variant = table.assign(
        model=table.model.str.removesuffix("_tuned"),
        variant=np.where(table.model.str.endswith("_tuned"), "tuned", "default"),
    )
    size_comparison, improvements, private, settings, final_metrics = [], [], [], [], []
    for dataset, (_, labels, groups) in raw.items():
        print(f"Part B improvement and error analysis | {dataset}", flush=True)
        size_phylo, _, _ = load_data(dataset, size_correct=True, phylo=True, verbose=False)
        size = size_phylo.loc[:, ~size_phylo.columns.str.startswith("phylo_")]
        for trait, y in labels.items():
            tuned = "logistic_regression_tuned"
            default_corrected, _, _ = evaluate_folds(
                "logistic_regression", size, y, groups, "genus"
            )
            corrected, predictions, _ = evaluate_folds(
                tuned, size, y, groups, "genus", diagnostics=True
            )
            phylo, _, _ = evaluate_folds(tuned, size_phylo, y, groups, "genus")
            sequence = [
                ("majority", raw_scores[dataset, "majority", trait]),
                ("logistic_default", raw_scores[dataset, "logistic_regression", trait]),
                ("logistic_tuned", raw_scores[dataset, tuned, trait]),
                ("logistic_tuned_size_corrected", corrected),
                ("logistic_tuned_size_corrected_plus_phylogeny", phylo),
            ]
            previous = None
            for step, folds in sequence:
                improvements.append(improvement_row(dataset, trait, step, folds, previous))
                previous = folds
                if step in ("logistic_tuned_size_corrected",
                            "logistic_tuned_size_corrected_plus_phylogeny"):
                    settings.extend(dict(dataset=dataset, trait=trait, variant=step,
                                         seed=row.seed, fold=row.fold, **row.params)
                                    for row in folds.itertuples())
                    for metric in ("macro_f1", "balanced_accuracy", "pr_auc", "precision", "recall"):
                        values = folds[metric]
                        feature_set = "size_corrected_plus_phylogeny" if step.endswith("phylogeny") else "size_corrected"
                        final_metrics.append(dict(
                            model=tuned, dataset=dataset, trait=trait, cv_type="genus",
                            feature_set=feature_set, metric=metric, mean=values.mean(),
                            std=values.std(ddof=0),
                        ))
            for variant, folds in (("default_size_corrected", default_corrected),
                                   ("tuned_size_corrected", corrected)):
                size_comparison.append(dict(model="logistic_regression", dataset=dataset,
                                            trait=trait, variant=variant, mean=folds.macro_f1.mean()))
            private.append(pd.concat(predictions, ignore_index=True).assign(
                model=tuned, dataset=dataset, trait=trait, feature_set="size_corrected", cv_type="genus"
            ))
    wide = pd.concat([raw_variant, pd.DataFrame(size_comparison)]).pivot(
        index=["model", "dataset", "variant"], columns="trait", values="mean"
    )
    wide.reindex(columns=[*TRAITS, "habitat_grouped"]).to_csv(
        RESULTS_DIR / "model_comparison_wide.csv"
    )
    pd.DataFrame(improvements).to_csv(RESULTS_DIR / "improvement_table.csv", index=False)
    pd.DataFrame(settings).to_csv(RESULTS_DIR / "final_logistic_parameters.csv", index=False)
    pd.DataFrame(final_metrics).to_csv(RESULTS_DIR / "final_logistic_metrics.csv", index=False)
    private_dir = RESULTS_DIR / "private"
    final_predictions = pd.concat(private, ignore_index=True)
    final_predictions.to_csv(private_dir / "final_logistic_oof_predictions.csv", index=False)
    write_error_summaries(final_predictions, private_dir)
