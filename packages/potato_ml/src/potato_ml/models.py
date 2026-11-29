"""
@File - models.py
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import optuna
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from xgboost import XGBRegressor

from potato_ml.features import preprocessor
from potato_ml.tasks import RANDOM_STATE, Task

Space = Callable[[optuna.Trial], dict[str, Any]]


@dataclass(frozen=True)
class ModelDef:
    estimator: Callable[..., Any]
    defaults: dict[str, Any] = field(default_factory=dict)
    preprocess: dict[str, Any] = field(default_factory=dict)
    space: Space | None = None
    baseline_trial: dict[str, Any] | None = None  # first trial when tuning


# predefinied config to pass
#  linear and distance models
SCALED = {
    "impute": "median",
    "scale": True,
    "missing_flags": True,
}

# trees: complete inputs, no scaling
IMPUTED = {
    "impute": "median",
    "scale": False,
    "missing_flags": True,
}

# boosters handle missing values themselves
NATIVE_NAN = {
    "impute": "none",
    "scale": False,
}


def _xgb_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 1800),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "min_child_weight": trial.suggest_float(
            "min_child_weight", 1.0, 20.0, log=True
        ),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        "gamma": trial.suggest_float("gamma", 0.0, 10.0),
    }


def _svr_space(trial: optuna.Trial) -> dict[str, Any]:
    c = trial.suggest_float("C", 1e-2, 1e3, log=True)
    epsilon = trial.suggest_float("epsilon", 1e-3, 1.0, log=True)
    gamma_mode = trial.suggest_categorical("gamma_mode", ["scale", "auto", "float"])
    gamma = (
        trial.suggest_float("gamma", 1e-8, 1.0, log=True)
        if gamma_mode == "float"
        else gamma_mode
    )
    return {"C": c, "epsilon": epsilon, "gamma": gamma}


def _ridge_space(trial: optuna.Trial) -> dict[str, Any]:
    return {"alpha": trial.suggest_float("alpha", 1e-3, 1e3, log=True)}


def _knn_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_neighbors": trial.suggest_int("n_neighbors", 3, 50),
        "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
    }


def _rf_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
        "max_depth": trial.suggest_int("max_depth", 4, 30),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 20),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
    }


def _lgbm_space(trial: optuna.Trial) -> dict[str, Any]:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 300, 3000),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 15, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 50.0, log=True),
    }


def _lgbm(**params):
    from lightgbm import (
        LGBMRegressor,
    )

    return LGBMRegressor(**params)


XGB_DEFAULTS = {
    "objective": "reg:squarederror",
    "tree_method": "hist",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
    "verbosity": 0,
    "n_estimators": 2000,
    "learning_rate": 0.03,
    "max_depth": 6,
    "min_child_weight": 1.0,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
    "reg_alpha": 0.0,
    "gamma": 0.0,
}

MODELS: dict[str, ModelDef] = {
    "baseline_mean": ModelDef(DummyRegressor, {"strategy": "mean"}, NATIVE_NAN),
    "baseline_env_mean": ModelDef(
        LinearRegression, {}, {**NATIVE_NAN, "use_numeric": False}
    ),
    "ridge": ModelDef(Ridge, {"alpha": 1.0}, SCALED, _ridge_space, {"alpha": 1.0}),
    "knn": ModelDef(
        KNeighborsRegressor,
        {"n_neighbors": 5, "weights": "uniform"},
        SCALED,
        _knn_space,
        {"n_neighbors": 5, "weights": "uniform"},
    ),
    "svr": ModelDef(
        SVR,
        {"kernel": "rbf", "C": 1.0, "epsilon": 0.1, "cache_size": 1000},
        SCALED,
        _svr_space,
        {"C": 1.0, "epsilon": 0.1, "gamma_mode": "scale"},
    ),
    "rf": ModelDef(
        RandomForestRegressor,
        {"n_estimators": 500, "n_jobs": -1, "random_state": RANDOM_STATE},
        IMPUTED,
        _rf_space,
    ),
    "xgb": ModelDef(
        XGBRegressor,
        XGB_DEFAULTS,
        NATIVE_NAN,
        _xgb_space,
        {
            k: XGB_DEFAULTS[k]
            for k in (
                "n_estimators",
                "learning_rate",
                "max_depth",
                "min_child_weight",
                "subsample",
                "colsample_bytree",
                "reg_lambda",
                "reg_alpha",
                "gamma",
            )
        },
    ),
    "lgbm": ModelDef(
        _lgbm,
        {
            "n_estimators": 5000,
            "learning_rate": 0.03,
            "num_leaves": 63,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "n_jobs": -1,
            "random_state": RANDOM_STATE,
            "verbose": -1,
        },
        NATIVE_NAN,
        _lgbm_space,
    ),
}


def build(
    model: str,
    task: Task,
    params: dict[str, Any] | None = None,
    preprocess: dict[str, Any] | None = None,
) -> Pipeline:
    """
    Preprocessing + estimator for a task. Steps are named "pre" and "est"
    """
    if model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {sorted(MODELS)}")

    spec = MODELS[model]
    pre = preprocessor(
        task.numeric, task.categorical, **{**spec.preprocess, **(preprocess or {})}
    )
    est = spec.estimator(**{**spec.defaults, **(params or {})})

    return Pipeline([("pre", pre), ("est", est)])
