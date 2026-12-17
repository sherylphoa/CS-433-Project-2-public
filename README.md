# Predicting ant ecology from morphology

CS-433 Machine Learning, ML4Science project (EPFL, autumn 2026), in collaboration with
the supervising lab at UNIL.

**Question.** Can we predict an ant species' ecology (diet, foraging behaviour,
habitat, nesting) from its morphology, how few traits are enough, and does the
phylogeny add anything? Models are evaluated on genera they have never seen, so a
model gets no credit for simply recognising close relatives.

**Team**

| Member | Role |
|---|---|
| Yilin Fang | data, cleaning, evaluation setup, phylogeny, reproducibility |
| Savana Chan | models and model comparison |
| Sheryl Phoa | trait importance, trait reduction, report, supervisor contact |

---

## 1. Get the code

### Before you start (install once)

You need **git, Python 3.10 or newer** and, if you like, **VS Code**. Then, in the folder where you keep projects:

```bash
git clone https://github.com/sherylphoa/CS-433-Project-2.git
cd CS-433-Project-2
```

## 2. Get the data

The data file `mor_eco.RData` comes from the supervisors and **must stay private**.
Obtain an authorised copy from the lab and put it in the ignored data directory:

```
CS-433-Project-2/data/mor_eco.RData
```

Check that git will ignore it (this must print a rule, not nothing):

```bash
git check-ignore -v data/mor_eco.RData
```

The file contains four objects: `tra_edd` (343 species x 4 ecological columns),
`mor_ton` (343 species x 9 traits), `mor_tri` (110 species x 20 traits) and `phy`
(phylogenetic tree with 343 tips).

## 3. Set up the environment

Run these from the repo folder. Do this once per computer.

**macOS** (Terminal)

```bash
python3 -m venv .venv
source .venv/bin/activate            
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

**Windows** (PowerShell)

```powershell
py -3 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Tested with Python 3.10.12; the package versions are pinned in `requirements.txt`. To use a package that is
not listed, add it to `requirements.txt` first, then push.

## 4. Repository layout

```
data/                (not in git) mor_eco.RData goes here
src/
  data.py            A: load_data(), cleaning, labels, features
  evaluate.py        A: evaluate(), genus-blocked and random CV, macro-F1, balanced accuracy, PR-AUC
  models.py          B: model definitions
  model_selection.py B: nested tuning grids, label-wise scores
  importance.py      C: grouped permutation importance, forward selection
  plotting.py        C: shared figure style (colours, PNG for slides, PDF for the report)
experiments/         experiment scripts and helpers
  explore_data.py        C: exploration figures
  compare_models.py      B: model comparison, tuning, random vs genus CV, size correction, 9 vs 20 traits
  part_b_diagnostics.py  B: paired comparisons, final logistic metrics, private error summaries
  baselines.py           C: always-positive and random-guess baselines
  habitat_threshold.py   B: nested threshold selection for the fine habitat labels
  phylogeny.py           A: does the phylogeny add anything to morphology?
  trait_importance.py    C: which traits matter
  forward_selection.py   C: how few traits are enough
  stability_summary.py   C: stability of forward selection across folds
  make_report_numbers.py C: writes the numbers and tables of the report from results/*.csv
results/             one CSV per experiment (per-species files go to results/private/, git-ignored)
figures/             plots for the slides and the report (PNG and PDF)
models/              local saved models (Git-ignored)
report/              LaTeX report: main.tex, sections/, references.bib; build with python report/build.py
run.py               regenerates the current experiment tables and figures
requirements.txt     Python packages
```

## 5. How to run

```bash
python run.py                          # regenerates experiment results, tables and figures
```

`run.py` runs, in this order: `explore_data.py`, `compare_models.py`, `baselines.py`,
`habitat_threshold.py`, `phylogeny.py`, `trait_importance.py`, `forward_selection.py`,
`stability_summary.py` and `make_report_numbers.py`. Each script can also be run on its own, for example
`python experiments/trait_importance.py --datasets ton`. Options of the trait scripts: `--model`
(default `logistic_regression`) and `--seeds`. Both trait scripts default to three outer
seeds (42, 43 and 44), with five held-out-genus folds per seed. Forward selection also accepts
`--max-steps` and `--n-jobs`. The full run uses those defaults and rebuilds the stability
table from the saved fold counts.

The report uses the model-labelled importance plots. The older
`fig_importance_ton.png` and `fig_importance_tri.png` are legacy plots.

Build the report afterwards:

```bash
python report/build.py                 # runs make_report_numbers.py, then LaTeX -> report/main.pdf
```

`build.py` needs a LaTeX installation (MacTeX or MiKTeX); without one, upload `report/` and `figures/` to
Overleaf and set `main.tex` as the main file. The numbers and tables
in `report/generated/` are written from `results/*.csv`.

### Reproduce the model comparison

With the lab file in `data/mor_eco.RData`, run these commands from the repository root
to regenerate the Part B outputs. The full pipeline already runs both scripts.

```bash
python experiments/compare_models.py
python experiments/habitat_threshold.py
```

`compare_models.py` calls [`part_b_diagnostics.py`](experiments/part_b_diagnostics.py)
automatically to generate the paired improvements, final logistic regression results,
and private error summaries.

- **Main comparison.** On both datasets, fit one binary classifier per label for
  diet, foraging, nesting, fine habitat and grouped habitat. Compare the six
  [default estimators](src/models.py) and the tuned variants of balanced logistic
  regression, random forest and histogram gradient boosting. The main scores use log
  morphology, five held-out-genus folds for each of seeds 42, 43 and 44, and three
  inner folds to choose the [hyperparameters](src/model_selection.py) by macro-F1.
  Report fold means and standard deviations for macro-F1, balanced accuracy,
  macro-precision, macro-recall and PR-AUC (average precision on continuous scores).
  The main logistic regression runs use a probability threshold of 0.5.
- **Follow-up comparisons.** Select the strongest configuration per dataset by mean
  macro-F1 across the four original targets, then compare random versus genus-held-out
  splits and raw versus size-corrected features. The matched comparison uses the same
  species, labels and genus folds for full `tri`, `tri` restricted to the eight
  retained `ton` measurements, and matched `ton`. Learning curves use 25%, 50%,
  75% and 100% of each outer training fold, with retuning on smaller subsets.
  Paired improvement steps compare majority, default and tuned logistic regression,
  size correction, and the addition of phylogeny within each target.
- **Habitat threshold comparison.** On fine habitat with size-corrected features,
  tune logistic regression and select one threshold per outer training split using
  three inner genus-held-out folds. Compare against fixed 0.5 and an always-positive
  baseline on the same outer test folds. The
  [threshold script](experiments/habitat_threshold.py) defines the candidate thresholds
  and tie-breaking rule.

**Results files** (all in `results/`):

| File | Content |
|---|---|
| `model_comparison.csv`, `model_comparison_wide.csv`, `model_per_label_f1.csv` | fold summaries, wide macro-F1 by model and feature variant, and positive-class F1 by label |
| `best_models.csv`, `nested_parameters.csv` | best model per dataset, settings chosen in each outer fold |
| `cv_comparison.csv`, `size_comparison.csv`, `matched_traits.csv` | random vs genus CV, raw vs size-corrected, eight shared vs 20 traits on the same species |
| `overfitting.csv`, `learning_curve.csv` | training and held-out diagnostics, including [learning curves](figures/learning_curve.png) |
| `improvement_table.csv`, `final_logistic_metrics.csv`, `final_logistic_parameters.csv` | paired macro-F1 changes by target, and metrics and fold settings for tuned size-corrected logistic regression with and without phylogeny |
| `habitat_threshold.csv`, `habitat_threshold_folds.csv` | nested decision threshold for fine habitat (summary and per fold) |
| `phylo.csv` | morphology only, phylogeny only, both |
| `baselines.csv` | always-positive and random-guess baselines |
| `importance.csv` | grouped permutation importance |
| `forward_selection.csv`, `forward_selection_stability.csv` | trait-reduction curves, how often each group is chosen |
| `private/` | held-out species-level predictions and error breakdowns, including `model_oof_predictions.csv` and `final_logistic_oof_predictions.csv` (Git-ignored) |

`explore_data.py` reads `data/mor_eco.RData`, applies the agreed label cleaning, and writes PNGs to
`figures/`: species per category for each trait, missing values and zeros per trait, species per genus, and correlation heatmaps (raw and size-corrected) for both morphology tables.

## 6. Conventions

- **Random seed:** `SEED = 42` everywhere.
- **Loader:** `load_data(dataset, size_correct=False, phylo=False, habitat="fine")` with
  `dataset` equal to `"ton"` or `"tri"`. Returns `X` (one row per species), `Y` (dict with one
  binary label table per trait: `"diet"`, `"forag"`, `"habitat"`, `"nesting"`) and `groups`
  (genus of each species). `habitat="fine"` keeps the 10 habitat codes; `"grouped"` uses the
  broad groups agreed with Agathe on Dec 7 (closed: RF, TDF, TF, BF; open: GR, SH, DE, TU, CO;
  human: UA, AgA; riparian: RZ), several per species; `"breadth"` gives one label per species
  (`closed_only`, `open_only` or `both`).
- **Evaluation:** `evaluate(model, X, y, groups, cv="genus")` with `cv` equal to `"genus"` or
  `"random"`. Returns macro-F1, balanced accuracy, PR-AUC (threshold-free), precision and
  recall (mean and standard deviation over folds). Labels are predicted with the default
  threshold 0.5. In your own fold loop, `_fit_predict_scores()` also returns the continuous
  scores, and `scores(y_true, y_pred, y_score)` adds PR-AUC.
- **Results format:** every experiment writes one CSV to `results/` with the columns
  `model, dataset, trait, cv_type, feature_set, metric, mean, std`.
- **Label cleaning:** split cells on `-`; `Ge` and `UU` are treated as missing; `TDF.GR`
  becomes `TDF` and `GR`; habitat `AA` is renamed `AgA` (army ant stays `AA` in foraging);
  `Cyphomyrmex rimosus` is dropped from the habitat task only; categories with fewer than
  10 species (counted on the species of the dataset loaded) are dropped and printed. A value of 0 means the body part is absent.
- **Known data errors:** two values copied wrongly from the literature are set to missing when
  the data are read (`KNOWN_ERRORS` in `src/data.py`).
- **Privacy:** keep the lab data and per-species outputs in the ignored `data/` and
  `results/private/` directories. Clear notebook outputs before committing. Keep saved models
  local unless approved by the lab. kNN and SVM models can store training rows.
  Keep the repository private until the owner resolves historical copies of the lab
  data and notebook outputs, including copies reachable through branches or pull requests.
- **Packages:** python only; add every new package to `requirements.txt`.
- **File paths in code**: build paths with `pathlib.Path`, never with hard-coded `/` or `\` strings, so the code runs on macOS and Windows.
