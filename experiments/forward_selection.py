"""trait reduction by forward selection (curve for -how few traits are enough?).

Model: B's logistic_regression. 
Features: size-corrected traits.
Selection runs inside each training fold (inner genus CV on the training rows only),
so the curve is not inflated by choosing traits on test species. 
For mor_tri the curve shows the first --max-steps steps plus the all-traits score.
Writes results/forward_selection.csv, results/forward_selection_stability.csv and
figures/fig_trait_reduction_<dataset>.png/.pdf.
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from joblib import cpu_count

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import SEED
from src.data import TRAITS, load_data
from src.evaluate import SEEDS
from src.evaluate import RESULTS_DIR
from src.importance import (curve_rows, forward_selection, group_correlated_traits,
                            merge_save, selection_frequency, smallest_set)
from src.models import get_models
from src.plotting import TRAIT_COLORS, TRAIT_NAMES, save_fig, set_style

warnings.filterwarnings("ignore")
FEATURE_SET = "size_corrected"
FRACTION = 0.95


def load_curves(dataset, model):
    """Read the forward-selection curves of one dataset and model from the results CSV."""
    df = pd.read_csv(RESULTS_DIR / "forward_selection.csv")
    df = df[(df["dataset"] == dataset) & (df["model"] == model)
            & df["metric"].str.startswith("fs_macro_f1")]
    curves = {}
    for trait, part in df.groupby("trait"):
        c = part.assign(n_traits=part["metric"].str.extract(r"n_traits=(\d+)")[0].astype(int))
        curves[trait] = c.sort_values("n_traits")[["n_traits", "mean", "std"]].reset_index(drop=True)
    return curves


def plot_curves(curves, dataset, model, n_groups):
    set_style()
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for trait in TRAITS:
        curve, color = curves[trait], TRAIT_COLORS[trait]
        x, y, sd = curve["n_traits"].to_numpy(), curve["mean"].to_numpy(), curve["std"].to_numpy()
        gap = len(x) > 1 and x[-1] - x[-2] > 1            # last point is "all traits"
        end = len(x) - 1 if gap else len(x)
        ax.plot(x[:end], y[:end], "-o", color=color, ms=4, label=TRAIT_NAMES[trait])
        ax.fill_between(x[:end], y[:end] - sd[:end], y[:end] + sd[:end], color=color,
                        alpha=0.10, lw=0)
        if gap:
            ax.plot(x[end - 1:], y[end - 1:], "--", color=color)
            ax.plot(x[-1], y[-1], "s", color=color, ms=5)
        k, score = smallest_set(curve, FRACTION)
        ax.plot(k, score, "*", color=color, ms=16, mec="black", mew=0.8, zorder=5)
    ax.set_xlabel("number of trait groups selected (forward selection)")
    ax.set_ylabel("macro-F1 on held-out genera")
    ax.set_title(f"How few traits are enough? mor_{dataset}, {model.replace('_', ' ')}")
    ax.set_xticks(range(1, n_groups + 1))
    ax.legend(title="ecological trait", loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.text(0.01, 0.01, f"star = fewest trait groups reaching {FRACTION:.0%} of the all-trait score; "
            "bands = std over folds and seeds", transform=ax.transAxes, fontsize=8, color="0.3")
    save_fig(fig, f"fig_trait_reduction_{dataset}_{model}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["ton", "tri"], choices=["ton", "tri"])
    ap.add_argument("--model", default="logistic_regression", choices=list(get_models()))
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=len(SEEDS), help="number of outer CV seeds")
    ap.add_argument("--n-estimators", type=int, default=None, help="trees (random forest only)")
    ap.add_argument("--n-jobs", type=int, default=min(6, cpu_count()),
                    help="parallel outer folds (-1 = all cores)")
    ap.add_argument("--traits", nargs="+", default=list(TRAITS), choices=list(TRAITS))
    args = ap.parse_args()
    seeds = tuple(SEED + k for k in range(args.seeds))

    for dataset in args.datasets:
        X, Y, groups = load_data(dataset, size_correct=True, verbose=False)
        trait_groups = group_correlated_traits(X)
        print(f"\nmor_{dataset}, {args.model}: {len(trait_groups)} trait groups, "
              f"max_steps={args.max_steps}, seeds={len(seeds)}")
        rows, stab = [], []
        for trait in args.traits:
            model = get_models()[args.model]
            if args.n_estimators and args.model == "random_forest":
                model.set_params(randomforestclassifier__n_estimators=args.n_estimators)
            t0 = time.time()
            curve, orders = forward_selection(model, X, Y[trait], groups, trait_groups, seeds=seeds,
                                              max_steps=args.max_steps, n_jobs=args.n_jobs)
            k, score = smallest_set(curve, FRACTION)
            freq = selection_frequency(orders)
            print(f"  {trait}: all traits {curve['mean'].iloc[-1]:.3f}; {k} group(s) reach "
                  f"{FRACTION:.0%} ({score:.3f}); most often first: "
                  f"{freq['group'].head(k).tolist()}  [{time.time() - t0:.0f}s]")
            rows += curve_rows(curve, args.model, dataset, trait, "genus", FEATURE_SET)
            freq.insert(0, "trait", trait)
            freq.insert(0, "dataset", dataset)
            freq.insert(0, "model", args.model)
            stab.append(freq)
        merge_save(rows, "forward_selection")
        stability = pd.concat(stab, ignore_index=True)
        path = RESULTS_DIR / "forward_selection_stability.csv"
        if path.exists():
            old = pd.read_csv(path)
            drop = ((old["model"] == args.model) & (old["dataset"] == dataset)
                    & old["trait"].isin(args.traits))
            stability = pd.concat([old[~drop], stability], ignore_index=True)
        stability.to_csv(path, index=False)
        curves = load_curves(dataset, args.model)
        if set(curves) >= set(TRAITS):
            plot_curves(curves, dataset, args.model, len(trait_groups))
    print("\nWrote results/forward_selection*.csv and figures/fig_trait_reduction_*.png")


if __name__ == "__main__":
    main()
