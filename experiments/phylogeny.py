"""Does the phylogeny add anything to morphology?  Owner: Part A.

Model: balanced logistic regression (the best model of Part B), median imputation and
scaling fitted inside each training fold.
Feature sets, compared on exactly the same folds:
    morphology            log traits (the default load_data features)
    phylogeny             first 10 principal coordinates of the patristic distances of the
                          tree (unsupervised: computed from the tree only, never the labels)
    morphology+phylogeny  both
Evaluation: genus-held-out CV and random CV, 5 folds x 3 seeds, for ton and tri, for the
four ecological traits plus grouped habitat (closed / open / human / riparian).
Under genus CV the test genera are unseen, so the tree can only help through broader
clades; under random CV close relatives are in training, so phylogeny-only shows how much
a model can score by recognising relatives.

Writes results/phylo.csv (team results format; feature_set "both_minus_morphology" holds
the paired per-fold difference), figures/fig_phylogeny.png/.pdf and the numbers quoted in
the report, report/generated/phylo_numbers.tex.
Run from the repo root:   python experiments/phylogeny.py
"""
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import TRAITS, load_data
from src.evaluate import SEEDS, _fit_predict_scores, get_splits, save_results, scores
from src.models import get_models
from src.plotting import BLUE, FIG_DIR, GREY, ORANGE, save_fig, set_style

warnings.filterwarnings("ignore")
MODEL = "logistic_regression"
FEATURE_SETS = ("morphology", "phylogeny", "morphology+phylogeny")
METRICS = ("macro_f1", "balanced_accuracy", "pr_auc")
TARGETS = (*TRAITS, "habitat_grouped")


def feature_tables(dataset):
    """Return {feature set: X} for one dataset (same species and order)."""
    X, _, _ = load_data(dataset, phylo=True, verbose=False)
    phylo_cols = [c for c in X.columns if c.startswith("phylo_")]
    return {"morphology": X.drop(columns=phylo_cols),
            "phylogeny": X[phylo_cols],
            "morphology+phylogeny": X}


def label_tables(dataset):
    _, Y, groups = load_data(dataset, verbose=False)
    _, Yg, _ = load_data(dataset, habitat="grouped", verbose=False)
    return {**Y, "habitat_grouped": Yg["habitat"]}, groups


def run_one(dataset, target, y, groups, tables, cv):
    """Per-fold scores of every feature set on the same folds."""
    folds = []
    for seed in SEEDS:
        model = get_models(seed)[MODEL]
        for fold, (tr, te) in enumerate(get_splits(y, groups.loc[y.index], cv=cv, seed=seed)):
            for fs, X in tables.items():
                Xy = X.loc[y.index]
                p, _, s = _fit_predict_scores(model, Xy.iloc[tr], y.iloc[tr], Xy.iloc[te])
                folds.append({"seed": seed, "fold": fold, "feature_set": fs,
                              **scores(y.iloc[te], p, s)})
    return pd.DataFrame(folds)


def summary_rows(folds, dataset, target, cv):
    tag = dict(model=MODEL, dataset=dataset, trait=target, cv_type=cv)
    rows = []
    for fs, part in folds.groupby("feature_set", sort=False):
        for m in METRICS:
            v = part[m].dropna()
            rows.append({**tag, "feature_set": fs, "metric": m, "mean": v.mean(), "std": v.std(ddof=0)})
    wide = folds.pivot_table(index=["seed", "fold"], columns="feature_set", values=list(METRICS))
    for m in METRICS:
        d = (wide[(m, "morphology+phylogeny")] - wide[(m, "morphology")]).dropna()
        rows.append({**tag, "feature_set": "both_minus_morphology", "metric": m,
                     "mean": d.mean(), "std": d.std(ddof=0)})
    return rows


def plot(res):
    """Gain in macro-F1 from adding the phylogeny to morphology (paired over the same
    folds), genus-held-out vs random CV. Whiskers: std of the per-fold differences.
    Sized for one column of the report (3.5 inches wide)."""
    set_style()
    names = {"diet": "Diet", "forag": "Foraging", "habitat": "Habitat",
             "nesting": "Nesting", "habitat_grouped": "Habitat (grouped)"}
    style = {"genus": (BLUE, "o", "genus-blocked CV"), "random": (ORANGE, "s", "random CV")}
    d = res[(res.feature_set == "both_minus_morphology") & (res.metric == "macro_f1")]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
    y = np.arange(len(TARGETS))[::-1]
    for ax, dataset in zip(axes, ("ton", "tri")):
        ax.axvline(0, color=GREY, lw=0.8)
        for cv in ("genus", "random"):
            sel = d[(d.dataset == dataset) & (d.cv_type == cv)].set_index("trait").loc[list(TARGETS)]
            color, marker, label = style[cv]
            ax.errorbar(sel["mean"], y + (0.15 if cv == "genus" else -0.15), xerr=sel["std"],
                        fmt=marker, ms=4, color=color, capsize=2, elinewidth=1, label=label)
        ax.set_yticks(y)
        ax.set_yticklabels([names[t] for t in TARGETS], fontsize=9)
        ax.set_title(f"mor_{dataset}", fontsize=10)
        ax.tick_params(axis="x", labelsize=9)
    axes[1].set_xlabel("Change in macro-F1 when adding\nthe phylogeny to morphology", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=8, handletextpad=0.3,
               columnspacing=1.0, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6)
    fig.savefig(FIG_DIR / "fig_phylogeny.pdf")
    return save_fig(fig, "fig_phylogeny")


def write_numbers(res):
    """LaTeX macros for report/sections/03b_phylogeny.tex, so the text follows the CSV."""
    diff = res[(res.feature_set == "both_minus_morphology") & (res.metric == "macro_f1")]
    genus, rand = diff[diff.cv_type == "genus"], diff[diff.cv_type == "random"]
    best = rand.loc[rand["mean"].idxmax()]
    f1 = res[(res.metric == "macro_f1") & (res.cv_type == "genus")].pivot_table(
        index=["dataset", "trait"], columns="feature_set", values="mean")
    gap = (f1["phylogeny"] - f1["morphology"]).abs().max()
    names = {"diet": "diet", "forag": "foraging", "habitat": "habitat",
             "nesting": "nesting", "habitat_grouped": "grouped habitat"}
    signed = lambda v: f"${v:+.2f}$"
    lines = ["% generated by experiments/phylogeny.py; do not edit",
             f"\\newcommand{{\\phyloGenusMin}}{{{signed(genus['mean'].min())}}}",
             f"\\newcommand{{\\phyloGenusMax}}{{{signed(genus['mean'].max())}}}",
             f"\\newcommand{{\\phyloGenusAllWithinStd}}{{{'yes' if (genus['mean'].abs() < genus['std']).all() else 'no'}}}",
             f"\\newcommand{{\\phyloRandomMax}}{{{signed(best['mean'])}}}",
             f"\\newcommand{{\\phyloRandomMaxWhere}}{{{names[best.trait]}, \\texttt{{mor\\_{best.dataset}}}}}",
             f"\\newcommand{{\\phyloOnlyGap}}{{{gap:.2f}}}"]
    path = Path(__file__).resolve().parent.parent / "report" / "generated" / "phylo_numbers.tex"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def main():
    rows = []
    for dataset in ("ton", "tri"):
        tables = feature_tables(dataset)
        Y, groups = label_tables(dataset)
        for target in TARGETS:
            for cv in ("genus", "random"):
                folds = run_one(dataset, target, Y[target], groups, tables, cv)
                rows += summary_rows(folds, dataset, target, cv)
            print(f"done: {dataset} {target}")
    path = save_results(rows, "phylo")
    res = pd.DataFrame(rows)
    fig = plot(res)
    numbers = write_numbers(res)
    print(f"wrote {path}, {fig} and {numbers}")
    view = res[(res.metric == "macro_f1")].pivot_table(
        index=["dataset", "trait"], columns=["cv_type", "feature_set"], values="mean")
    print(view.round(3).to_string())


if __name__ == "__main__":
    main()
