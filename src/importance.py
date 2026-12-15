"""Trait importance and trait reduction. 

Why size-corrected traits? On raw measurements every trait is a proxy for body size
(all of them have |Spearman correlation| > 0.8), so no trait could be told apart.

Two safeguards against over-optimistic results:
  * importance is measured on held-out genus folds (test species come from genera
    that were not seen in training);
  * forward selection is run inside each training fold, so the choice of traits
    never sees the test species of that fold.
"""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.multioutput import MultiOutputClassifier
from sklearn.base import clone

from src import SEED
from src.evaluate import RESULT_COLUMNS, RESULTS_DIR, get_splits, save_results
from src.model_selection import trait_scores

SUFFIXES = ("_absent", "_per_WL")     # added by src.data to the base trait names

DEFAULT_SEEDS = {"ton": 3, "tri": 3}

# ------ trait groups ------
def trait_key(column):
    """Base trait name of a feature column: 'Eye_L_EL_per_WL' and 'Eye_L_EL_absent'
    both belong to the trait 'Eye_L_EL'."""
    for suffix in SUFFIXES:
        if column.endswith(suffix):
            return column[: -len(suffix)]
    return column


def group_label(columns):
    """Readable name of a group of columns, e.g. 'Head_L_HL+Tot_lat_L_LHL'."""
    return "+".join(sorted({trait_key(c) for c in columns}))


def group_correlated_traits(X, threshold=0.8):
    """Partition the columns of X into groups that are permuted / selected together.

    Columns whose |Spearman correlation| exceeds `threshold` (directly or through a
    chain) form one group; a trait's '<trait>_absent' indicator always joins the
    group of the trait itself. Columns that correlate with nothing are returned as
    one-element groups, so every column appears in exactly one group.
    Run it on size-corrected traits (raw traits all correlate through body size).
    """
    cols = [c for c in X.columns if not c.endswith("_absent")]
    corr = X[cols].corr(method="spearman")
    parent = {c: c for c in cols}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if abs(corr.loc[a, b]) > threshold:        # NaN compares as False
                parent[find(a)] = find(b)
    groups = {}
    for c in cols:
        groups.setdefault(find(c), []).append(c)
    out = list(groups.values())
    for c in X.columns:                                 # attach the *_absent indicators
        if c.endswith("_absent"):
            home = next((g for g in out if any(trait_key(m) == trait_key(c) for m in g)), None)
            if home is None:
                out.append([c])
            else:
                home.append(c)
    return out


# ------ fitting helpers ------
def _fit_predictor(model, X_train, y_train):
    """Fit one classifier per label and return a function X -> 0/1 predictions.
    A label that is constant in the training fold is predicted as that constant."""
    y_train = np.asarray(y_train)
    varying = np.array([len(np.unique(y_train[:, j])) == 2 for j in range(y_train.shape[1])])
    constant = y_train[0]
    fitted = None
    if varying.any():
        base = model if isinstance(model, MultiOutputClassifier) else MultiOutputClassifier(model)
        fitted = clone(base).fit(X_train, y_train[:, varying])

    def predict(X):
        pred = np.tile(constant, (len(X), 1))
        if fitted is not None:
            pred[:, varying] = np.asarray(fitted.predict(X)).reshape(len(X), -1)
        return pred.astype(int)

    return predict


def _prepare(X, y, groups):
    y = pd.DataFrame(y)
    return X.loc[y.index], y, pd.Series(groups).loc[y.index]


def _flatten(trait_groups, chosen):
    return [c for i in chosen for c in trait_groups[i]]


# ------ permutation importance ------
def grouped_permutation_importance(model, X, y, groups, trait_groups=None, cv="genus",
                                   seeds=(SEED,), n_splits=5, n_repeats=5):
    """Permutation importance on held-out genus folds; correlated traits are
    permuted together as one group.

    For every test fold the model is fitted on the training fold, then the columns
    of one group are shuffled in the test fold and the drop in macro-F1 is recorded. 
    Importance = macro-F1 on the intact test fold minus macro-F1 on the shuffled one, 
    averaged over `n_repeats` shuffles, then over folds and `seeds`. 
    Larger = the model relies more on that group.

    Returns a DataFrame sorted by importance with columns
        group, columns, mean, std (over folds), n_folds
    and the macro-F1 without shuffling in df.attrs["baseline_macro_f1"] = (mean, std).
    """
    X, y, groups = _prepare(X, y, groups)
    if trait_groups is None:
        trait_groups = group_correlated_traits(X)
    rng = np.random.default_rng(SEED)
    per_fold = {i: [] for i in range(len(trait_groups))}
    baselines = []
    for seed in seeds:
        for tr, te in get_splits(y, groups, cv=cv, seed=seed, n_splits=n_splits):
            predict = _fit_predictor(model, X.iloc[tr], y.iloc[tr])
            X_te, y_te = X.iloc[te], y.iloc[te]
            base = trait_scores(y_te, predict(X_te))["macro_f1"]
            baselines.append(base)
            for i, cols in enumerate(trait_groups):
                drops = []
                for _ in range(n_repeats):
                    shuffled = X_te.copy()
                    shuffled[list(cols)] = X_te[list(cols)].to_numpy()[rng.permutation(len(X_te))]
                    drops.append(base - trait_scores(y_te, predict(shuffled))["macro_f1"])
                per_fold[i].append(np.nanmean(drops) if np.isfinite(drops).any() else np.nan)
    rows = []
    for i, cols in enumerate(trait_groups):
        v = np.array(per_fold[i], dtype=float)
        rows.append({"group": group_label(cols), "columns": list(cols),
                     "mean": float(np.nanmean(v)), "std": float(np.nanstd(v)),
                     "n_folds": int(np.isfinite(v).sum())})
    out = pd.DataFrame(rows).sort_values("mean", ascending=False, ignore_index=True)
    out.attrs["baseline_macro_f1"] = (float(np.nanmean(baselines)), float(np.nanstd(baselines)))
    return out


# ------ forward selection ------
def _inner_score(model, X, y, splits):
    """Mean macro-F1 over inner folds (folds without a defined score are skipped)."""
    values = []
    for a, b in splits:
        predict = _fit_predictor(model, X.iloc[a], y.iloc[a])
        values.append(trait_scores(y.iloc[b], predict(X.iloc[b]))["macro_f1"])
    values = [v for v in values if np.isfinite(v)]
    return float(np.mean(values)) if values else -np.inf


def _forward_one_fold(model, X, y, groups, trait_groups, tr, te, inner_splits, max_steps, seed):
    X_tr, y_tr, g_tr = X.iloc[tr], y.iloc[tr], groups.iloc[tr]
    inner = get_splits(y_tr, g_tr, cv="genus", seed=seed, n_splits=inner_splits)
    remaining = list(range(len(trait_groups)))
    chosen, test_scores = [], []
    for _ in range(max_steps):
        best, best_score = remaining[0], -np.inf
        for j in remaining:                              # choice uses training rows only
            cols = _flatten(trait_groups, chosen + [j])
            score = _inner_score(model, X_tr[cols], y_tr, inner)
            if score > best_score:
                best, best_score = j, score
        chosen.append(best)
        remaining.remove(best)
        cols = _flatten(trait_groups, chosen)
        predict = _fit_predictor(model, X_tr[cols], y_tr)
        test_scores.append(trait_scores(y.iloc[te], predict(X.iloc[te][cols]))["macro_f1"])
    full = None
    if len(trait_groups) > max_steps:                    # all traits, no selection
        cols = _flatten(trait_groups, range(len(trait_groups)))
        predict = _fit_predictor(model, X_tr[cols], y_tr)
        full = trait_scores(y.iloc[te], predict(X.iloc[te][cols]))["macro_f1"]
    return chosen, test_scores, full


def forward_selection(model, X, y, groups, trait_groups=None, cv="genus", seeds=(SEED,),
                      n_splits=5, inner_splits=3, max_steps=None, n_jobs=1):
    """Forward selection of traits, run inside each training fold only, so that
    the trait choice never sees test data.

    In every outer genus fold: starting with no traits, add the group of correlated
    traits that gives the best macro-F1 in an inner genus CV on the training rows,
    repeat; after each step score the model on the held-out fold. If `max_steps` is
    smaller than the number of groups, the point for "all traits" is added at the end.

    Returns (curve, orders):
        curve   DataFrame with columns n_traits (number of groups), mean, std
                (macro-F1 over outer folds and seeds)
        orders  one list of group labels per outer fold and seed (order in which they were chosen)
    """
    X, y, groups = _prepare(X, y, groups)
    if trait_groups is None:
        trait_groups = group_correlated_traits(X)
    K = len(trait_groups)
    max_steps = K if max_steps is None else min(max_steps, K)
    tasks = [(seed, tr, te) for seed in seeds
             for tr, te in get_splits(y, groups, cv=cv, seed=seed, n_splits=n_splits)]
    results = Parallel(n_jobs=n_jobs)(
        delayed(_forward_one_fold)(model, X, y, groups, trait_groups, tr, te,
                                   inner_splits, max_steps, seed) for seed, tr, te in tasks)
    rows = []
    for k in range(max_steps):
        v = np.array([r[1][k] for r in results], dtype=float)
        rows.append({"n_traits": k + 1, "mean": float(np.nanmean(v)), "std": float(np.nanstd(v))})
    if K > max_steps:
        v = np.array([r[2] for r in results], dtype=float)
        rows.append({"n_traits": K, "mean": float(np.nanmean(v)), "std": float(np.nanstd(v))})
    labels = [group_label(g) for g in trait_groups]
    orders = [[labels[i] for i in r[0]] for r in results]
    return pd.DataFrame(rows), orders


def smallest_set(curve, fraction=0.95):
    """Smallest number of trait groups whose mean macro-F1 reaches `fraction` of the
    value with all traits (the last row of the curve). Returns (n_traits, mean)."""
    full = curve["mean"].iloc[-1]
    ok = curve[curve["mean"] >= fraction * full]
    row = ok.iloc[0]
    return int(row["n_traits"]), float(row["mean"])


def selection_frequency(orders, top=3):
    """Count top selections across all outer folds and average the recorded ranks."""
    names = sorted({g for order in orders for g in order})
    n_folds = len(orders)
    rows = []
    for g in names:
        ranks = [order.index(g) + 1 for order in orders if g in order]
        top_count = sum(rank <= top for rank in ranks)
        rows.append({"group": g,
                     f"count_in_first_{top}": top_count,
                     "n_folds": n_folds,
                     f"freq_in_first_{top}": top_count / n_folds,
                     "mean_rank": float(np.mean(ranks))})
    return pd.DataFrame(rows).sort_values([f"freq_in_first_{top}", "mean_rank"],
                                          ascending=[False, True], ignore_index=True)


# ------ results format ------
def importance_rows(imp, model, dataset, trait, cv_type, feature_set):
    rows = [{"model": model, "dataset": dataset, "trait": trait, "cv_type": cv_type,
             "feature_set": feature_set, "metric": f"perm_importance|{r.group}",
             "mean": r.mean, "std": r.std} for r in imp.itertuples()]
    base = imp.attrs.get("baseline_macro_f1")
    if base:
        rows.append({"model": model, "dataset": dataset, "trait": trait, "cv_type": cv_type,
                     "feature_set": feature_set, "metric": "macro_f1_all_traits",
                     "mean": base[0], "std": base[1]})
    return rows


def curve_rows(curve, model, dataset, trait, cv_type, feature_set):
    """Rows for a forward-selection curve."""
    return [{"model": model, "dataset": dataset, "trait": trait, "cv_type": cv_type,
             "feature_set": feature_set, "metric": f"fs_macro_f1|n_traits={int(r.n_traits)}",
             "mean": r.mean, "std": r.std} for r in curve.itertuples()]


def merge_save(rows, name, key=("model", "dataset", "trait", "cv_type", "feature_set")):
    """Write rows to results/<name>.csv, replacing older rows of the same experiment
    (same model, dataset, trait, cv_type and feature_set) and keeping the others."""
    new = pd.DataFrame(rows, columns=RESULT_COLUMNS)
    path = RESULTS_DIR / f"{name}.csv"
    if path.exists():
        old = pd.read_csv(path)
        keep = ~old.set_index(list(key)).index.isin(new.set_index(list(key)).index)
        new = pd.concat([old[keep], new], ignore_index=True)
    return save_results(new.to_dict("records"), name)


assert RESULT_COLUMNS == ["model", "dataset", "trait", "cv_type", "feature_set", "metric", "mean", "std"]
