"""Write every number and table of the report from results/*.csv.

Why: in the project 1 review the abstract quoted a number that appeared in no table. Here the
abstract, the text and the tables are generated from the same CSV files, so they cannot disagree.

Writes to report/generated/:
    numbers.tex          macros such as \tonBestMacro used in the abstract and the text
                         (an input that is missing gives the text "??")
    table_models.tex     macro-F1 per model, trait and dataset, with baselines      [section 3]
    table_skill.tex      best model against the always-positive baseline + balanced accuracy
    table_reduction.tex  smallest set of trait groups that keeps 95% of the macro-F1  [section 4]
    table_importance.tex top trait groups per ecological trait

Inputs (results/): model_comparison, best_models, cv_comparison, size_comparison, matched_traits,
overfitting; baselines, importance, forward_selection, forward_selection_stability.
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.data import TRAITS
from src.evaluate import RESULTS_DIR
from src.importance import smallest_set
from src.plotting import TRAIT_NAMES

OUT = ROOT / "report" / "generated"
FRACTION = 0.95
IMPORTANCE_MODEL = "logistic_regression"      # the best model, used for importance and reduction
NICE_NAME = {"majority": "majority class", "always_positive": "always positive",
          "stratified_random": "random guess", "logistic_regression": "balanced logistic regression",
          "logistic_regression_tuned": "balanced logistic regression, tuned",
          "knn": "kNN", "svm_rbf": "SVM (RBF)", "random_forest": "random forest",
          "random_forest_tuned": "random forest, tuned", "hist_gradient_boosting": "gradient boosting",
          "hist_gradient_boosting_tuned": "gradient boosting, tuned"}
MODEL_ORDER = ["majority", "always_positive", "stratified_random", "logistic_regression",
               "logistic_regression_tuned", "knn",
               "svm_rbf", "random_forest", "random_forest_tuned", "hist_gradient_boosting",
               "hist_gradient_boosting_tuned"]
PAIRED_EXAMPLES = (
    ("tonDietDefaultDelta", "ton", "diet", "logistic_default"),
    ("triHabitatTunedDelta", "tri", "habitat", "logistic_tuned"),
    ("triHabitatSizeDelta", "tri", "habitat", "logistic_tuned_size_corrected"),
)


def tex(text):
    return str(text).replace("_", r"\_").replace("+", " + ")


def read(name):
    path = RESULTS_DIR / f"{name}.csv"
    if not path.exists():
        print(f"  (missing results/{name}.csv: related numbers print as ??)")
        return None
    return pd.read_csv(path)


def trait_means(df, metric, **where):
    """{trait: (mean, std)} of one metric for the rows matching `where`."""
    part = df[df["metric"] == metric]
    for key, value in where.items():
        part = part[part[key] == value]
    return {r.trait: (r.mean, r.std) for r in part.itertuples()}


def overall(df, metric, **where):
    """Mean over the four ecological traits (how the best model is ranked)."""
    values = trait_means(df, metric, **where)
    if not all(trait in values for trait in TRAITS):
        return None
    return float(np.mean([values[trait][0] for trait in TRAITS]))


def cell(v, pm=True):
    return "--" if v is None else (f"${v[0]:.2f}\\pm{v[1]:.2f}$" if pm else f"{v:.2f}")


def check_consistency(imp, fs):
    """Warn when importance.csv and forward_selection.csv come from different runs (e.g. different
    numbers of seeds): the "all traits" macro-F1 must be the same in both tables of the report."""
    last = fs.assign(k=fs["metric"].str.extract(r"n_traits=(\d+)")[0].astype(float)) \
             .sort_values("k").groupby(["dataset", "trait"]).tail(1).set_index(["dataset", "trait"])["mean"]
    base = imp[imp["metric"] == "macro_f1_all_traits"].set_index(["dataset", "trait"])["mean"]
    bad = [(d, t, round(base[(d, t)], 3), round(last[(d, t)], 3)) for (d, t) in base.index
           if (d, t) in last.index and abs(base[(d, t)] - last[(d, t)]) > 0.005]
    if bad:
        print("WARNING: importance.csv and forward_selection.csv disagree on the all-trait macro-F1 "
              "(different seeds?). Rerun both with the same --seeds. (dataset, trait, importance, forward):")
        for row in bad:
            print("   ", row)
    return bad


def captions_above(folder):
    """IEEE style puts table captions above the table: move a caption and label written after a
    single tabular to just before it (tables already in that order are left unchanged)."""
    pattern = re.compile(r"(\\begin\{tabular\}.*?\\end\{tabular\}\n)(\\caption\{.*?\}\n\\label\{[^}]*\}\n)", re.S)
    for path in sorted(folder.glob("table_*.tex")):
        text = path.read_text(encoding="utf-8")
        if text.count("\\begin{tabular}") == 1:
            path.write_text(pattern.sub(lambda m: m.group(2) + m.group(1), text), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models-only", action="store_true",
                        help="Refresh Part B numbers and tables, keeping trait-analysis outputs.")
    args = parser.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    macros = {}

    def put(name, value):
        macros[name] = "??" if value is None else (f"{value:.2f}" if isinstance(value, float) else str(value))

    imp, fs, stab = (None, None, None) if args.models_only else (
        read("importance"), read("forward_selection"), read("forward_selection_stability")
    )
    comp, best, base = read("model_comparison"), read("best_models"), read("baselines")
    cvc, size, matched, over = read("cv_comparison"), read("size_comparison"), read("matched_traits"), read("overfitting")
    improvement = read("improvement_table")
    threshold = read("habitat_threshold")

    # ------------------------------------------------------------------ model comparison (B) + baselines
    bestname = {}
    for ds in ("ton", "tri"):
        row = best[best["dataset"] == ds].iloc[0] if best is not None and (best["dataset"] == ds).any() else None
        bestname[ds] = row["model"] if row is not None else None
        put(f"{ds}BestName", None if row is None else NICE_NAME.get(row["model"], row["model"]))
        mdl = bestname[ds]
        have = comp is not None and mdl is not None
        for metric, suffix in (("pr_auc", "AP"), ("precision", "Precision"), ("recall", "Recall")):
            value = overall(comp[comp["dataset"] == ds], metric, model=mdl,
                            cv_type="genus", feature_set="raw") if have else None
            put(f"{ds}Best{suffix}", f"{value:.3f}" if value is not None else None)
        # Constant scores give average precision equal to test-fold label prevalence.
        prevalence = overall(base[base["dataset"] == ds], "pr_auc", model="always_positive",
                             cv_type="genus", feature_set="raw") if base is not None else None
        put(f"{ds}APPrevalence", f"{prevalence:.3f}" if prevalence is not None else None)
        best_f1 = overall(comp[comp["dataset"] == ds], "macro_f1", model=mdl) if have else None
        put(f"{ds}BestMacro", f"{best_f1:.3f}" if best_f1 is not None else None)
        best_ba = overall(comp[comp["dataset"] == ds], "balanced_accuracy", model=mdl) if have else None
        put(f"{ds}BestBA", f"{best_ba:.3f}" if best_ba is not None else None)   # headline score: 3 decimals
        ba = trait_means(comp[(comp["dataset"] == ds) & (comp["model"] == mdl)], "balanced_accuracy") if have else {}
        others = [ba[t][0] for t in TRAITS if t != "habitat" and t in ba]
        put(f"{ds}BAHabitat", ba["habitat"][0] if "habitat" in ba else None)
        put(f"{ds}BAOtherMin", min(others) if others else None)
        put(f"{ds}BAOtherMax", max(others) if others else None)
        majority = None if comp is None else overall(comp[comp["dataset"] == ds], "macro_f1", model="majority")
        put(f"{ds}Majority", f"{majority:.3f}" if majority is not None else None)
        all_pos = None if base is None else overall(base[base["dataset"] == ds], "macro_f1", model="always_positive")
        put(f"{ds}AllPos", f"{all_pos:.3f}" if all_pos is not None else None)   # headline score: 3 decimals
        put(f"{ds}RandomGuess", None if base is None else overall(base[base["dataset"] == ds], "macro_f1", model="stratified_random"))
        if cvc is not None and mdl is not None:
            part = cvc[(cvc["dataset"] == ds) & (cvc["model"] == mdl)]
            genus = overall(part, "macro_f1", cv_type="genus")
            random = overall(part, "macro_f1", cv_type="random")
            put(f"{ds}GenusCV", genus)
            put(f"{ds}RandomCV", random)
            put(f"{ds}RandomGain", f"{random - genus:+.3f}" if genus is not None and random is not None else None)
        else:
            put(f"{ds}GenusCV", None), put(f"{ds}RandomCV", None)
            put(f"{ds}RandomGain", None)
        if size is not None and mdl is not None:
            part = size[(size["dataset"] == ds) & (size["model"] == mdl)]
            put(f"{ds}SizeRaw", overall(part, "macro_f1", feature_set="raw"))
            put(f"{ds}SizeCorr", overall(part, "macro_f1", feature_set="size_corrected"))
            delta = overall(part, "macro_f1", feature_set="size_corrected_minus_raw")
            put(f"{ds}SizeDelta", f"{delta:+.3f}" if delta is not None else None)
        else:
            put(f"{ds}SizeRaw", None), put(f"{ds}SizeCorr", None)
            put(f"{ds}SizeDelta", None)
        threshold_gain = None
        if threshold is not None:
            rows = threshold.loc[threshold.dataset.eq(ds) & threshold.metric.eq("macro_f1")
                                 & threshold.model.eq("logistic_regression_tuned_nested_minus_fixed"), "mean"]
            if len(rows) == 1:
                threshold_gain = f"{rows.iloc[0]:+.3f}"
        put(f"{ds}HabitatThresholdGain", threshold_gain)
        if improvement is not None:
            added = improvement.loc[
                improvement.dataset.eq(ds) & improvement.trait.isin(TRAITS)
                & improvement.step.eq("logistic_tuned_size_corrected_plus_phylogeny"),
                "delta_mean",
            ]
            put(f"{ds}PhyloDelta", f"{added.mean():+.3f}" if len(added) == len(TRAITS) else None)
    for name, dataset, trait, step in PAIRED_EXAMPLES:
        value = None
        if improvement is not None:
            row = improvement.loc[improvement["dataset"].eq(dataset) & improvement["trait"].eq(trait)
                                  & improvement["step"].eq(step), ["delta_mean", "delta_std"]]
            if len(row) == 1:
                mean, std = row.iloc[0]
                value = f"{mean:+.3f}\\pm{std:.3f}"
        put(name, value)
    matched_scores = []
    for key, ds, feat in (("matchedAll", "tri", "all_traits"), ("matchedCommon", "tri", "common_traits"),
                          ("matchedTon", "ton", "common_traits_matched_species")):
        value = None if matched is None else overall(matched[matched["dataset"] == ds], "macro_f1", feature_set=feat)
        matched_scores.append(value)
        put(key, value)
    spread = None if None in matched_scores else f"{max(matched_scores) - min(matched_scores):.3f}"
    put("matchedMacroSpread", spread)
    if over is not None:
        part = over[over["model"] == "random_forest"]
        train, test = part[part["metric"] == "train_macro_f1"]["mean"], part[part["metric"] == "macro_f1"]["mean"]
        put("rfTrainMacro", float(train.mean()) if len(train) else None)
        put("rfTestMacro", float(test.mean()) if len(test) else None)
    else:
        put("rfTrainMacro", None), put("rfTestMacro", None)

    # tables: macro-F1 per model and trait, one table per dataset (supervisor's suggestion:
    # mor_ton and mor_tri shown separately), placed together in one float
    if comp is not None:
        both = pd.concat([comp, base]) if base is not None else comp
        head = "Model & " + " & ".join(TRAIT_NAMES[t] for t in TRAITS) + " & Mean & Grouped habitat"
        captions = {
            "ton": ("Macro-F1 on held-out genera, \\texttt{mor\\_ton} (9 traits, 343 species; mean $\\pm$ "
                    "std over folds and seeds; raw log traits). ``Mean'' is the mean over the four "
                    "ecological traits, the criterion used to pick the best model.", "tab:models"),
            "tri": ("As Table~\\ref{tab:models}, for \\texttt{mor\\_tri} (20 traits, 110 species).",
                    "tab:models_tri"),
        }
        blocks = []
        for ds in ("ton", "tri"):
            lines = []
            for model in [m for m in MODEL_ORDER if m in set(both["model"])]:
                part = both[(both["dataset"] == ds) & (both["model"] == model) & (both["cv_type"] == "genus")
                            & (both["feature_set"] == "raw")]
                tm = trait_means(part, "macro_f1")
                cells = [cell(tm.get(t)) for t in TRAITS]
                cells += [cell(overall(part, "macro_f1"), pm=False), cell(tm.get("habitat_grouped"))]
                lines.append(f"{NICE_NAME.get(model, tex(model))} & " + " & ".join(cells) + r" \\")
            caption, label = captions[ds]
            # IEEE style: table captions go above the table, so each caption sits on its own table
            blocks.append(f"\\caption{{{caption}}}\n\\label{{{label}}}\n"
                          + "\\begin{tabular}{l" + "c" * 6 + "}\n\\toprule\n" + head + "\\\\\n\\midrule\n"
                          + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")
        (OUT / "table_models.tex").write_text(
            "% generated by experiments/make_report_numbers.py; do not edit\n"
            "\\begin{table*}[t]\\centering\\footnotesize\\setlength{\\tabcolsep}{4pt}\n"
            + blocks[0] + "\\vspace{10pt}\n" + blocks[1] + "\\end{table*}\n")

    # table: best model against the always-positive baseline
    if comp is not None and base is not None and best is not None:
        lines = []
        for ds in ("ton", "tri"):
            mdl = bestname[ds]
            for t in TRAITS:
                f1 = trait_means(comp[(comp["dataset"] == ds) & (comp["model"] == mdl)], "macro_f1").get(t)
                ba = trait_means(comp[(comp["dataset"] == ds) & (comp["model"] == mdl)], "balanced_accuracy").get(t)
                ap = trait_means(base[(base["dataset"] == ds) & (base["model"] == "always_positive")], "macro_f1").get(t)
                genus_raw = dict(cv_type="genus", feature_set="raw")
                pr = trait_means(comp[(comp["dataset"] == ds) & (comp["model"] == mdl)], "pr_auc", **genus_raw).get(t)
                prev = trait_means(base[(base["dataset"] == ds) & (base["model"] == "always_positive")],
                                   "pr_auc", **genus_raw).get(t)
                lines.append(f"{ds} & {TRAIT_NAMES[t]} & {cell(f1)} & {cell(ap)} & {cell(pr)} & {cell(prev)} & {cell(ba)} \\\\")
        (OUT / "table_skill.tex").write_text(
            "% generated by experiments/make_report_numbers.py; do not edit\n"
            "\\begin{table}[t]\\centering\\scriptsize\\setlength{\\tabcolsep}{2pt}\n\\begin{tabular}{llccccc}\n\\toprule\n"
            " & & \\multicolumn{2}{c}{Macro-F1} & \\multicolumn{2}{c}{PR-AUC} & Bal. acc.\\\\\n"
            "Data & Trait & model & all-pos. & model & prevalence & model\\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Best model against the baselines on held-out genera: macro-F1 against a classifier "
            "that predicts every label, PR-AUC against the label prevalence (the PR-AUC of constant scores), "
            "and the balanced accuracy of the best model (0.5 = chance).}\n\\label{tab:skill}\n\\end{table}\n")

    # ------------------------------------------------------------------ trait importance / reduction (C)
    if imp is not None and fs is not None and stab is not None:
        check_consistency(imp[imp["model"] == IMPORTANCE_MODEL], fs[fs["model"] == IMPORTANCE_MODEL])
        imp, fs = imp[imp["model"] == IMPORTANCE_MODEL], fs[fs["model"] == IMPORTANCE_MODEL]
        if "model" in stab.columns:
            stab = stab[stab["model"] == IMPORTANCE_MODEL]
        rows_imp, rows_fs = [], []
        for ds in ("ton", "tri"):
            full, sizes = [], []
            for trait in TRAITS:
                part = imp[(imp["dataset"] == ds) & (imp["trait"] == trait)]
                b = part[part["metric"] == "macro_f1_all_traits"].iloc[0]
                top = part[part["metric"].str.startswith("perm_importance|")].sort_values("mean", ascending=False).head(3)
                names = ", ".join(f"{tex(r.metric.split('|')[1])} ({r.mean:.2f})" for r in top.itertuples())
                rows_imp.append(f"{ds} & {TRAIT_NAMES[trait]} & ${b['mean']:.2f}\\pm{b['std']:.2f}$ & {names} \\\\")
                full.append(b["mean"])
                c = fs[(fs["dataset"] == ds) & (fs["trait"] == trait)].copy()
                c["n_traits"] = c["metric"].str.extract(r"n_traits=(\d+)")[0].astype(int)
                c = c.sort_values("n_traits")
                n, score = smallest_set(c[["n_traits", "mean"]], FRACTION)
                last = c.iloc[-1]
                chosen = stab[(stab["dataset"] == ds) & (stab["trait"] == trait)] \
                    .sort_values(["freq_in_first_3", "mean_rank"], ascending=[False, True])["group"].head(n).tolist()
                rows_fs.append(f"{ds} & {TRAIT_NAMES[trait]} & ${last['mean']:.2f}\\pm{last['std']:.2f}$ & {n} & "
                               f"${score:.2f}$ & {tex(', '.join(chosen))} \\\\")
                sizes.append(n)
            put(f"{ds}MacroMin", float(min(full))), put(f"{ds}MacroMax", float(max(full)))
            put(f"{ds}GroupsMin", str(min(sizes))), put(f"{ds}GroupsMax", str(max(sizes)))
        (OUT / "table_importance.tex").write_text(
            "% generated by experiments/make_report_numbers.py; do not edit\n"
            "\\begin{table*}[t]\\centering\\small\n\\begin{tabular}{llc>{\\raggedright\\arraybackslash}p{0.40\\textwidth}}\n\\toprule\n"
            "Data & Trait & macro-F1, all traits & Top trait groups (drop in macro-F1 when shuffled)\\\\\n\\midrule\n"
            + "\n".join(rows_imp) + "\n\\bottomrule\n\\end{tabular}\n"
            "\\caption{Permutation importance on held-out genera (size-corrected traits, balanced logistic regression). "
            "$\\pm$ is the standard deviation over folds.}\n\\label{tab:importance}\n\\end{table*}\n")
        (OUT / "table_reduction.tex").write_text(
            "% generated by experiments/make_report_numbers.py; do not edit\n"
            "\\begin{table*}[t]\\centering\\small\n\\begin{tabular}{llccc>{\\raggedright\\arraybackslash}p{0.30\\textwidth}}\n\\toprule\n"
            "Data & Trait & macro-F1, all & Groups needed & macro-F1 with them & Groups chosen most often\\\\\n\\midrule\n"
            + "\n".join(rows_fs) + "\n\\bottomrule\n\\end{tabular}\n"
            f"\\caption{{Smallest number of trait groups whose macro-F1 reaches {FRACTION * 100:.0f}\\% of the all-trait value "
            "(forward selection inside each training fold, held-out genera).}\n\\label{tab:reduction}\n\\end{table*}\n")
    elif args.models_only:
        previous = (OUT / "numbers.tex").read_text(encoding="utf-8")
        for name, value in re.findall(r"^\\newcommand\{\\(\w+)\}\{(.*)\}$", previous, re.MULTILINE):
            macros.setdefault(name, value)
    else:
        for ds in ("ton", "tri"):
            for k in ("MacroMin", "MacroMax", "GroupsMin", "GroupsMax"):
                put(f"{ds}{k}", None)

    captions_above(OUT)
    (OUT / "numbers.tex").write_text("% generated by experiments/make_report_numbers.py; do not edit\n"
                                     + "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    missing = [k for k, v in macros.items() if v == "??"]
    print("Wrote report/generated/ (numbers.tex + tables).",
          f"Macros with ?? (missing inputs): {missing}" if missing else "All numbers filled.")
    return macros


if __name__ == "__main__":
    main()
