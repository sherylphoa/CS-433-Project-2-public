"""grouped permutation importance of the morphological traits.

Model: B's logistic_regression.
Features: size-corrected traits (each trait / Weber's length, logged, plus log Weber's
length). 
Evaluation: held-out genus folds, repeated with several seeds. 
Correlated traits (|Spearman| > 0.8) are shuffled together as one group.
Writes results/importance.csv (team results format) and figures/fig_importance_<dataset>.png/.pdf.
"""
import argparse
import warnings
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import SEED
from src.data import TRAITS, load_data
from src.importance import (group_correlated_traits, grouped_permutation_importance,
                            importance_rows, merge_save)
from src.models import get_models
from src.plotting import TRAIT_NAMES, set_style, save_fig

warnings.filterwarnings("ignore")
FEATURE_SET = "size_corrected"


def plot_heatmap(mean, std, baselines, dataset, model):
    """Rows: trait groups (most important first); columns: the four ecological traits.
    Cells whose importance is within one standard deviation of zero are printed in grey."""
    set_style()
    order = mean.mean(axis=1).sort_values(ascending=False).index
    mean, std = mean.loc[order], std.loc[order]
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(mean) + 2.4))
    im = ax.imshow(mean.to_numpy(), cmap="Blues", vmin=0, aspect="auto")
    ax.set_xticks(range(mean.shape[1]))
    ax.set_xticklabels([f"{TRAIT_NAMES[t]}\n(macro-F1 {baselines[t]:.2f})" for t in mean.columns])
    ax.set_yticks(range(len(mean)))
    ax.set_yticklabels(mean.index)
    ax.xaxis.tick_top()
    top = np.nanmax(mean.to_numpy())
    for i in range(mean.shape[0]):
        for j in range(mean.shape[1]):
            v, s = mean.iat[i, j], std.iat[i, j]
            noisy = v <= s
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="#1f2937" if noisy else ("white" if v > 0.6 * top else "black"),
                    style="italic" if noisy else "normal")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, shrink=0.8, label="drop in macro-F1 when the trait is shuffled")
    ax.set_title(f"Trait importance, mor_{dataset}, {model.replace('_', ' ')}", pad=38)
    fig.text(0.01, 0.005, "size-corrected traits, held-out genera; grey italic = within one "
             "std over folds of zero", fontsize=8, color="0.3")
    save_fig(fig, f"fig_importance_{dataset}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ton", "tri"], choices=["ton", "tri"])
    ap.add_argument("--model", default="logistic_regression", choices=list(get_models()))
    ap.add_argument("--seeds", type=int, default=3, help="number of CV seeds")
    ap.add_argument("--repeats", type=int, default=10, help="shuffles per group and fold")
    ap.add_argument("--traits", nargs="+", default=list(TRAITS), choices=list(TRAITS))
    args = ap.parse_args()
    seeds = tuple(SEED + k for k in range(args.seeds))

    for dataset in args.datasets:
        X, Y, groups = load_data(dataset, size_correct=True, verbose=False)
        trait_groups = group_correlated_traits(X)
        print(f"\nmor_{dataset}, {args.model}: {len(trait_groups)} trait groups")
        rows, mean, std, baselines = [], {}, {}, {}
        for trait in args.traits:
            imp = grouped_permutation_importance(get_models()[args.model], X, Y[trait], groups,
                                                 trait_groups, seeds=seeds, n_repeats=args.repeats)
            rows += importance_rows(imp, args.model, dataset, trait, "genus", FEATURE_SET)
            mean[trait], std[trait] = imp.set_index("group")["mean"], imp.set_index("group")["std"]
            baselines[trait] = imp.attrs["baseline_macro_f1"][0]
            print(f"  {trait}: macro-F1 {baselines[trait]:.3f} | top: "
                  + ", ".join(f"{g} ({v:.3f}±{std[trait][g]:.3f})"
                              for g, v in mean[trait].head(3).items()))
        merge_save(rows, "importance")
        if len(mean) == len(TRAITS):
            plot_heatmap(pd.DataFrame(mean), pd.DataFrame(std), baselines, dataset, args.model)
    print("\nWrote results/importance.csv and figures/fig_importance_*.png")


if __name__ == "__main__":
    main()
