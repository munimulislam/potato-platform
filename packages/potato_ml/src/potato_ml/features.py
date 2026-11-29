"""
@File - features.py

One preprocessing function. Each model in models.py says which options it needs.
Only sklearn classes are used, so a saved model never depends on this package's import path:
SolanumAI loads it with scikit-learn and xgboost alone.
"""

from collections.abc import Sequence
from typing import Literal

from sklearn.compose import ColumnTransformer
from sklearn.experimental import (
    enable_iterative_imputer,  # noqa: F401 (makes IterativeImputer importable)
)
from sklearn.impute import IterativeImputer, KNNImputer, MissingIndicator, SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from potato_ml.tasks import RANDOM_STATE

Impute = Literal["none", "median", "mean", "knn", "iterative"]


def _imputer(impute: Impute):
    match impute:
        case "median" | "mean":
            return SimpleImputer(strategy=impute)
        case "knn":
            return KNNImputer(n_neighbors=15)
        case "iterative":
            return IterativeImputer(
                max_iter=10, random_state=RANDOM_STATE, initial_strategy="median"
            )
    raise ValueError(f"unknown impute option: {impute!r}")


def preprocessor(
    numeric: Sequence[str],
    categorical: Sequence[str],
    *,
    impute: Impute = "median",
    scale: bool = True,
    missing_flags: bool = True,
    use_numeric: bool = True,
) -> ColumnTransformer:
    transformers = []

    if use_numeric:
        steps = ([_imputer(impute)] if impute != "none" else []) + (
            [StandardScaler()] if scale else []
        )
        transformers.append(
            ("num", make_pipeline(*steps) if steps else "passthrough", list(numeric))
        )

        if missing_flags and impute != "none":
            transformers.append(
                ("missing", MissingIndicator(features="all"), list(numeric))
            )

    if categorical:
        transformers.append(
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="missing"),
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ),
                list(categorical),
            )
        )

    return ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=True
    )
