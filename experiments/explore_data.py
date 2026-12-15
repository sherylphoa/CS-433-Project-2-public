"""Exploration figures for the ant ecomorphology project.

Uses src.data.load_data and src.plotting to write PNGs to figures/:
    fig_category_counts   species per category for each ecological trait
    fig_missing_values    missing values and zeros per morphological trait
    fig_genus_sizes       species per genus
    fig_corr_ton, fig_corr_tri   trait correlations, raw vs size-corrected
Also prints the categories dropped by the 10-species rule and the groups of
correlated traits that are later shuffled / selected together.
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import (DROP_COLUMNS, MIN_SPECIES, TRAITS, _read_raw, genus_of, load_data,
                      make_labels)
from src.importance import group_correlated_traits, group_label, trait_key
from src.plotting import (BLUE, GREY, TRAIT_NAMES, VERMILLION, save_fig, set_style)

warnings.filterwarnings("ignore")
CORR_THRESHOLD = 0.8


def fig_category_counts():
    eco = _read_raw()[0]
    eco = eco.set_axis([str(s) for s in eco.index], axis=0)
    Y = make_labels(eco, eco.index, min_species=0, verbose=False)   # keep every category
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.8))
    n_dropped = 0
    for ax, trait in zip(axes, TRAITS):
        counts = Y[trait].sum().sort_values()
        small = counts < MIN_SPECIES
        n_dropped += int(small.sum())
        ax.barh(counts.index, counts.values, color=[VERMILLION if s else BLUE for s in small])
        ax.axvline(MIN_SPECIES, ls="--", c="k", lw=0.8)
        ax.set_title(f"{TRAIT_NAMES[trait]} ({len(Y[trait])} species)", fontsize=11)
        ax.set_xlabel("number of species")
        print(f"{TRAIT_NAMES[trait]}: dropped (<{MIN_SPECIES} species): "
              f"{counts[small].to_dict()}")
    axes[0].set_ylabel("category")
    fig.suptitle(f"{n_dropped} rare categories (red) have fewer than {MIN_SPECIES} species "
                 "and are dropped", y=1.04, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig_category_counts")


def fig_missing():
    _, ton, tri, _ = _read_raw()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2),
                             gridspec_kw={"width_ratios": [ton.shape[1], tri.shape[1]]})
    for ax, df, name, dataset in zip(axes, (ton, tri), ("mor_ton", "mor_tri"), ("ton", "tri")):
        x, w = np.arange(df.shape[1]), 0.4
        ax.bar(x - w / 2, df.isna().sum().values, w, color=VERMILLION, label="missing (NaN)")
        ax.bar(x + w / 2, (df == 0).sum().values, w, color=GREY, label="zero (= absent)")
        labels = [f"{c} (not used)" if c in DROP_COLUMNS[dataset] else str(c) for c in df.columns]
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=90)
        ax.set_title(f"{name}: {df.shape[1]} traits, {len(df)} species", fontsize=11)
        ax.set_ylabel("number of species")
        ax.legend()
    fig.suptitle("Missing values and zeros per morphological trait", y=1.02,
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig_missing_values")


def fig_genus():
    eco = _read_raw()[0]
    genus = genus_of([str(s) for s in eco.index])
    counts = genus.value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [1, 1.2]})
    axes[0].hist(counts, bins=np.arange(1, counts.max() + 2) - 0.5, color=BLUE)
    axes[0].set_xlabel("species per genus")
    axes[0].set_ylabel("number of genera")
    axes[0].set_title(f"{counts.size} genera, {(counts == 1).sum()} with one species", fontsize=11)
    top = counts.head(10).iloc[::-1]
    axes[1].barh(top.index, top.values, color=BLUE)
    axes[1].set_xlabel("number of species")
    axes[1].set_title("Ten largest genera", fontsize=11)
    fig.suptitle("Species are unevenly spread across genera: why we hold out whole genera",
                 y=1.03, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "fig_genus_sizes")


def corr_panel(ax, X, title):
    cols = [c for c in X.columns if not c.endswith("_absent")]
    corr = X[cols].corr(method="spearman")
    n = len(cols)
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    names = [trait_key(c) for c in cols]
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(names, fontsize=8)
    ax.set_title(title, fontsize=11)
    ax.spines[:].set_visible(False)
    groups = [g for g in group_correlated_traits(X, CORR_THRESHOLD)
              if len({trait_key(c) for c in g}) > 1]
    return im, groups


def fig_corr():
    for dataset in ("ton", "tri"):
        X_raw, _, _ = load_data(dataset, size_correct=False, verbose=False)
        X_sc, _, _ = load_data(dataset, size_correct=True, verbose=False)
        side = 5.6 if dataset == "ton" else 7.2
        fig, axes = plt.subplots(1, 2, figsize=(2 * side + 1.5, side + 0.6), layout="constrained")
        im, g_raw = corr_panel(axes[0], X_raw, "raw traits: all follow body size")
        im, g_sc = corr_panel(axes[1], X_sc, "size-corrected (trait / Weber's length)")
        fig.colorbar(im, ax=axes, shrink=0.7, label="Spearman correlation")
        fig.suptitle(f"mor_{dataset}: correlation between morphological traits",
                     fontsize=13, fontweight="bold")
        save_fig(fig, f"fig_corr_{dataset}")
        print(f"mor_{dataset}: groups with |rho| > {CORR_THRESHOLD}")
        print("   raw:           ", [group_label(g) for g in g_raw])
        print("   size-corrected:", [group_label(g) for g in g_sc] or "none")


def main():
    set_style()
    fig_category_counts()
    fig_missing()
    fig_genus()
    fig_corr()
    print("Figures written to figures/")


if __name__ == "__main__":
    main()
