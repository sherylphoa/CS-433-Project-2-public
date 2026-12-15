"""trivial baselines that put macro-F1 and balanced accuracy in context.

Macro-F1 is the mean F1 of the POSITIVE class over labels, so a classifier that says "yes"
to every label already scores 2p/(1+p) per label (p = share of species with the label),
about 0.3 to 0.5 for our labels. The majority-class baseline (src.models) predicts "no"
for every rare label and scores close to 0, which makes models look better than they are.
These two baselines are therefore reported next to it:

  always_positive    predicts every label for every species  (macro-F1 = 2p/(1+p), balanced acc. 0.5)
  stratified_random  guesses each label at random with its training frequency

Same evaluation as the models (src.evaluate.evaluate: genus-held-out CV, 3 seeds, raw
log features). Writes results/baselines.csv.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sklearn.dummy import DummyClassifier

from src import SEED
from src.data import load_data
from src.evaluate import evaluate, save_results, to_rows

warnings.filterwarnings("ignore")
BASELINES = {
    "always_positive": lambda: DummyClassifier(strategy="constant", constant=1),
    "stratified_random": lambda: DummyClassifier(strategy="stratified", random_state=SEED),
}


def main():
    rows = []
    for dataset in ("ton", "tri"):
        X, Y, groups = load_data(dataset, verbose=False)
        _, grouped, _ = load_data(dataset, habitat="grouped", verbose=False)
        targets = {**Y, "habitat_grouped": grouped["habitat"]}
        for name, make in BASELINES.items():
            for trait, labels in targets.items():
                result = evaluate(make(), X, labels, groups, cv="genus")
                rows += to_rows(result, name, dataset, trait, "genus", "raw")
                print(f"{dataset} {name:18s} {trait:8s} macro-F1 {result['macro_f1'][0]:.3f}"
                      f"  balanced acc. {result['balanced_accuracy'][0]:.3f}")
    save_results(rows, "baselines")
    print("Wrote results/baselines.csv")


if __name__ == "__main__":
    main()
