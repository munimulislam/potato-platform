"""
@File - evaluate.py
Cross-validation and metrics.
"""

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from potato_ml.data import TaskData

Folds = list[tuple[np.ndarray, np.ndarray]]
MakeModel = Callable[[TaskData], Pipeline]

METRICS = ("rmse", "mae", "r2", "pearson_r", "spearman_variety")
MEDIUM_MAX_MISSING = 0.5


def group_folds(
    data: TaskData, n_splits: int = 5, group_col: str | None = None
) -> Folds:
    groups = data.frame[group_col or data.task.group_col]
    if groups.nunique() < n_splits:
        raise ValueError(f"{groups.nunique()} groups is fewer than {n_splits} folds")
    return list(GroupKFold(n_splits=n_splits).split(data.frame, groups=groups))


def missing_fraction(data: TaskData) -> np.ndarray:
    return data.frame[list(data.task.numeric)].isna().mean(axis=1).to_numpy()


def missing_band(fraction: np.ndarray) -> np.ndarray:
    return np.select(
        [fraction == 0, fraction <= MEDIUM_MAX_MISSING],
        ["complete", "medium"],
        "incomplete",
    )


def cross_validate(
    data: TaskData,
    make_model: MakeModel,
    folds: Folds,
    *,
    max_train_missing: float | None = None,
    train_rows: np.ndarray | None = None,
    test_rows: np.ndarray | None = None,
) -> pd.DataFrame:
    task = data.task
    y = data.y
    missing = missing_fraction(data)
    id_cols = list(dict.fromkeys([*task.keys, task.group_col, task.env_col, "year"]))
    parts = []

    for fold, (train_idx, test_idx) in enumerate(folds):
        if train_rows is not None:
            train_idx = train_idx[train_rows[train_idx]]
        if test_rows is not None:
            test_idx = test_idx[test_rows[test_idx]]
        if max_train_missing is not None:
            train_idx = train_idx[missing[train_idx] <= max_train_missing]
        if len(train_idx) == 0 or len(test_idx) == 0:
            continue

        train = data.subset(train_idx)
        model = make_model(train)
        model.fit(train.X, train.y)

        test = data.frame.iloc[test_idx]
        part = test[id_cols].copy()
        part["fold"] = fold
        part["n_train"] = len(train_idx)
        part["missing_frac"] = missing[test_idx]
        part["missing_band"] = missing_band(missing[test_idx])
        part["y_true"] = y[test_idx]
        part["y_pred"] = np.asarray(model.predict(test[task.features]), dtype=float)
        parts.append(part)

    if not parts:
        raise ValueError("no fold had both training and test rows")
    return pd.concat(parts, ignore_index=True)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) < 2:
        return dict.fromkeys(("rmse", "mae", "r2", "pearson_r"), math.nan)
    varies = np.std(y_true) > 0 and np.std(y_pred) > 0
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred)),
        "pearson_r": float(np.corrcoef(y_true, y_pred)[0, 1]) if varies else math.nan,
    }


def _variety_spearman(preds: pd.DataFrame, group_col: str) -> float:
    means = preds.groupby(group_col)[["y_true", "y_pred"]].mean()
    return (
        float(means["y_true"].corr(means["y_pred"], method="spearman"))
        if len(means) > 1
        else math.nan
    )


def fold_scores(
    preds: pd.DataFrame, group_col: str, by: str | None = None
) -> pd.DataFrame:
    """Metrics per fold, and per value of by group col when given."""
    keys = ["fold", *([by] if by else [])]
    rows = []

    for key, g in preds.groupby(keys, sort=True):
        row = dict(zip(keys, key))
        row.update(metrics(g["y_true"].to_numpy(), g["y_pred"].to_numpy()))
        row["spearman_variety"] = _variety_spearman(g, group_col)
        row["n"] = len(g)
        rows.append(row)

    return pd.DataFrame(rows)


def summary(
    preds: pd.DataFrame, group_col: str, by: str | None = None
) -> dict[str, float]:
    """Mean and standard error over folds: {"rmse": .., "rmse_se": ..}.
    With `by`, one set per value, suffixed: rmse__ne, rmse_se__ne, ..."""
    scores = fold_scores(preds, group_col, by)
    slices = scores.groupby(by, sort=True) if by else [(None, scores)]
    out: dict[str, float] = {}

    for value, g in slices:
        suffix = f"__{value}" if by else ""
        for m in METRICS:
            v = g[m].dropna()
            out[f"{m}{suffix}"] = float(v.mean()) if len(v) else math.nan
            out[f"{m}_se{suffix}"] = (
                float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else math.nan
            )
    return out
