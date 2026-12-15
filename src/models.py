"""Model definitions. """
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import SEED


def get_models(seed=SEED):
    """Return unfitted estimators; evaluate() wraps each in MultiOutputClassifier.

    All estimators that require complete inputs receive median imputation inside
    the estimator pipeline, so imputation is fitted separately within each fold.
    """
    return {
        "majority": DummyClassifier(strategy="most_frequent"),
        "logistic_regression": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(
                max_iter=3000, class_weight="balanced", random_state=seed
            ),
        ),
        "random_forest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(
                class_weight="balanced", random_state=seed, n_jobs=1
            ),
        ),
        "hist_gradient_boosting": make_pipeline(
            SimpleImputer(strategy="median"),
            HistGradientBoostingClassifier(
                class_weight="balanced", random_state=seed
            ),
        ),
        "knn": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5, weights="distance"),
        ),
        "svm_rbf": make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            SVC(kernel="rbf", class_weight="balanced"),
        ),
    }
