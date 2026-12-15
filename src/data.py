"""Data loading, cleaning, labels and features. 

Every label table can have fewer rows than X (e.g. Cyphomyrmex rimosus has no
habitat after cleaning), so always align with `y.index`; `evaluate()` does this
for you.
"""
from functools import lru_cache
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from src import SEED  # noqa: F401  (use SEED = 42 everywhere)

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "mor_eco.RData"
TRAITS = ("diet", "forag", "habitat", "nesting")

# column of tra_edd behind each trait name used in the code
TRAIT_COLUMNS = {"diet": "diet", "forag": "forag_behavior",
                 "habitat": "habitat_types", "nesting": "nesting_types"}

MIN_SPECIES = 10        # team rule: categories with fewer species are dropped
N_PHYLO = 10            # number of phylogenetic eigenvectors added when phylo=True
SIZE_COLUMN = "Weber_L_WL"

# Total length is missing for 107 of 343 species after cleaning, so it is not used in mor_ton.
DROP_COLUMNS = {"ton": ["Total_L_TL"], "tri": []}

# Values copied wrongly from the literature (checked by Tongyi, Dec 7): set to missing
# when the data are read, so every script sees the corrected tables.
KNOWN_ERRORS = {
    "mor_ton": [
        ("Formica obscuriventris", "Weber_L_WL"),
        ("Pachycondyla purpurascens", "Total_L_TL"),
    ],
}

# Broad habitat groups (Agathe, Dec 7), applied after clean_codes().
HABITAT_GROUPS = {
    "closed": ["RF", "TDF", "TF", "BF"],       # forests
    "open": ["GR", "SH", "DE", "TU", "CO"],    # grassland, scrub, desert, tundra, coast
    "human": ["UA", "AgA"],                    # urban and agricultural areas
    "riparian": ["RZ"],                        # riparian zones (kept apart: often wooded)
}
HABITAT_MODES = ("fine", "grouped", "breadth")


# ----------------------------------------------------------------------------- raw data
@lru_cache(maxsize=None)
def _read_raw(path=str(DATA_PATH)):
    """Read the four objects of mor_eco.RData once and cache them. The values listed
    in KNOWN_ERRORS are set to missing (NaN)."""
    import rdata
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Get mor_eco.RData from the lab and put it in data/ "
            "(see README, section 2).")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # rdata warns that it has no 'phylo' class
        raw = rdata.read_rda(path)
    for table, cells in KNOWN_ERRORS.items():
        df = raw[table] = raw[table].copy()
        for species, column in cells:
            df.loc[species, column] = np.nan
    return raw["tra_edd"], raw["mor_ton"], raw["mor_tri"], raw["phy"]


def genus_of(index):
    """Genus = first word of the species name."""
    return pd.Series([s.split()[0] for s in index], index=index, name="genus")


# ----------------------------------------------------------------------------- labels
def clean_codes(column, cell):
    """Split one multi-label cell (e.g. 'GRO-LIT-TAL') into clean category codes.

    Rules agreed with the supervisor: split on '-'; in habitat, 'Ge' and 'UU' are
    treated as missing, 'TDF.GR' becomes 'TDF' and 'GR', and 'AA' (agricultural
    areas) is renamed 'AgA' so it cannot be confused with army ant ('AA' in foraging).
    """
    codes = []
    for code in str(cell).split("-"):
        code = code.strip()
        if not code:
            continue
        if column == "habitat_types":
            if code in ("Ge", "UU"):
                continue
            if code == "TDF.GR":
                codes += ["TDF", "GR"]
                continue
            if code == "AA":
                code = "AgA"
        codes.append(code)
    return sorted(set(codes))


def group_habitat(codes, mode="fine"):
    """Turn clean habitat codes into the labels used for `mode`:
    "fine"     the codes themselves (RF, GR, ...)
    "grouped"  the broad groups of HABITAT_GROUPS (closed, open, human, riparian)
    "breadth"  one label per species: closed_only, open_only or both (species with
               neither forest nor open habitat get no label)
    """
    if mode == "fine":
        return codes
    group_of = {c: g for g, cs in HABITAT_GROUPS.items() for c in cs}
    groups = sorted({group_of[c] for c in codes})
    if mode == "grouped":
        return groups
    if mode == "breadth":
        closed, open_ = "closed" in groups, "open" in groups
        if closed and open_:
            return ["both"]
        return ["closed_only"] if closed else (["open_only"] if open_ else [])
    raise ValueError(f"habitat must be one of {HABITAT_MODES}")


def make_labels(eco, species, min_species=MIN_SPECIES, habitat="fine", verbose=True):
    """Return {trait: 0/1 DataFrame} for the given species.

    Species left with no code for a trait (Cyphomyrmex rimosus for habitat) are
    removed from that trait only. Categories with fewer than `min_species`
    species among `species` are dropped and printed. `habitat` chooses the habitat
    labels (see group_habitat); grouping happens before the 10-species rule.
    """
    Y = {}
    for trait in TRAITS:
        col = TRAIT_COLUMNS[trait]
        codes = eco.loc[species, col].apply(lambda v: clean_codes(col, v))
        if trait == "habitat":
            codes = codes.apply(lambda cs: group_habitat(cs, habitat))
        codes = codes[codes.apply(len) > 0]
        cats = sorted({c for cs in codes for c in cs})
        y = pd.DataFrame(0, index=codes.index, columns=cats, dtype=int)
        for sp, cs in codes.items():
            y.loc[sp, cs] = 1
        counts = y.sum()
        dropped = counts[counts < min_species]
        y = y.drop(columns=dropped.index)
        y = y.loc[y.sum(axis=1) > 0]             # species whose only codes were dropped
        if verbose and (len(dropped) or len(y) < len(species)):
            msg = f"[load_data] {trait}: {y.shape[1]} categories, {len(y)} species"
            if len(dropped):
                msg += f"; dropped (<{min_species} species): {dropped.to_dict()}"
            print(msg)
        Y[trait] = y
    return Y


# ----------------------------------------------------------------------------- features
def log_features(mor):
    """Log of each measurement. A 0 means the body part is absent: the column gets a
    0/1 indicator '<trait>_absent' and its log value is set to the column minimum of
    the present values. Missing values (NaN) stay NaN (impute inside your model
    pipeline, on the training folds only)."""
    out = {}
    for col in mor.columns:
        v = mor[col].astype(float)
        zero = v == 0
        logv = np.log(v.where(~zero))
        if zero.any():
            logv[zero] = logv.min()
            out[f"{col}_absent"] = zero.astype(int)
        out[col] = logv
    X = pd.DataFrame(out, index=mor.index)
    absent = [c for c in X.columns if c.endswith("_absent")]
    return X[[c for c in X.columns if c not in absent] + absent]


def size_corrected(mor):
    """Each trait divided by Weber's length, then logged (features v2).
    log(Weber's length) is kept as the one size variable."""
    other = mor.drop(columns=SIZE_COLUMN)
    ratios = other.div(mor[SIZE_COLUMN], axis=0)
    X = log_features(ratios)
    X.columns = [c if c.endswith("_absent") else f"{c}_per_WL"
                 for c in X.columns]
    X.insert(0, f"log_{SIZE_COLUMN}", np.log(mor[SIZE_COLUMN].astype(float)))
    return X


@lru_cache(maxsize=None)
def phylo_eigenvectors(n=N_PHYLO):
    """First `n` principal coordinates (PCoA) of the patristic distances between the
    343 tips of `phy`. Uses only the tree, never the labels."""
    phy = _read_raw()[3]
    edge = np.asarray(phy["edge"]).astype(int)
    length = np.asarray(phy["edge.length"], dtype=float)
    tips = [str(t) for t in phy["tip.label"]]
    n_tips = len(tips)
    parent_edge = {child: i for i, (_, child) in enumerate(edge)}
    # A[i, e] = 1 if edge e lies on the path from the root to tip i
    A = np.zeros((n_tips, len(edge)))
    for tip in range(1, n_tips + 1):
        node = tip
        while node in parent_edge:
            e = parent_edge[node]
            A[tip - 1, e] = 1
            node = edge[e, 0]
    depth = A @ length
    shared = (A * length) @ A.T                       # root-to-MRCA distance
    D = depth[:, None] + depth[None, :] - 2 * shared  # patristic distance
    J = np.eye(n_tips) - 1 / n_tips
    B = -0.5 * J @ (D ** 2) @ J
    vals, vecs = np.linalg.eigh(B)
    order = np.argsort(vals)[::-1][:n]
    coords = vecs[:, order] * np.sqrt(np.clip(vals[order], 0, None))
    return pd.DataFrame(coords, index=tips, columns=[f"phylo_{k + 1}" for k in range(n)])


# ----------------------------------------------------------------------------- main entry
def load_data(dataset="ton", size_correct=False, phylo=False, habitat="fine",
              species=None, verbose=True):
    """Return (X, Y, groups).

    dataset       "ton" (9 traits, 343 species) or "tri" (20 traits, 110 species)
    size_correct  divide each trait by Weber's length, then log (features v2)
    phylo         add the first 10 phylogenetic eigenvectors as extra columns
    habitat       "fine" (10 habitat codes), "grouped" (closed, open, human,
                  riparian; several per species) or "breadth" (closed_only,
                  open_only or both; one per species)
    species       optional list of species to keep (e.g. the 110 species of "tri",
                  for a fair 9 vs 20 traits comparison); the 10-species rule for
                  categories is then applied to these species only
    verbose       print the categories that are dropped

    X       DataFrame, one row per species (index = species name). Log traits;
            '<trait>_absent' 0/1 columns where a trait is 0; NaN where missing.
            In "ton", Total_L_TL is not used (missing for 106 species). The two
            literature typos in KNOWN_ERRORS are NaN.
    Y       dict {"diet", "forag", "habitat", "nesting"}; each value is a
            DataFrame of 0/1 columns, one per category (categories with fewer
            than 10 species are dropped and printed). Its index can be a subset
            of X.index: align with X.loc[y.index].
    groups  Series with the genus of each species (first word of the name)
    """
    if dataset not in ("ton", "tri"):
        raise ValueError('dataset must be "ton" or "tri"')
    eco, ton, tri, _ = _read_raw()
    eco = eco.set_axis([str(s) for s in eco.index], axis=0)
    mor = (ton if dataset == "ton" else tri).drop(columns=DROP_COLUMNS[dataset])
    mor.columns = [str(c) for c in mor.columns]
    mor.index = pd.Index([str(s) for s in mor.index])
    if species is not None:
        mor = mor.loc[[str(s) for s in species]]

    X = size_corrected(mor) if size_correct else log_features(mor)
    if phylo:
        X = X.join(phylo_eigenvectors().loc[X.index])
    X.index.name = "species"
    Y = make_labels(eco, X.index, habitat=habitat, verbose=verbose)
    groups = genus_of(X.index)
    return X, Y, groups
