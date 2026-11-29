"""
@File - tuning.py
Optuna search over a model's own space
"""

from collections.abc import Iterable
from typing import Any

import optuna
from optuna.samplers import TPESampler

from potato_ml.data import TaskData
from potato_ml.evaluate import cross_validate, fold_scores, group_folds
from potato_ml.models import MODELS, build
from potato_ml.tasks import RANDOM_STATE


def tune(
    data: TaskData,
    model: str,
    n_trials: int,
    *,
    n_splits: int = 5,
    seed: int = RANDOM_STATE,
    seed_trials: Iterable[dict[str, Any]] = (),
) -> tuple[dict[str, Any], optuna.Study]:
    space = MODELS[model].space

    if space is None:
        raise ValueError(f"model {model!r} has no search space")

    folds = group_folds(data, n_splits)

    def objective(trial: optuna.Trial) -> float:
        params = space(trial)
        preds = cross_validate(
            data, lambda _train: build(model, data.task, params), folds
        )
        return float(fold_scores(preds, data.task.group_col)["rmse"].mean())

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=TPESampler(seed=seed))

    for trial in seed_trials:
        study.enqueue_trial(trial)

    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    best = space(optuna.trial.FixedTrial(study.best_params))

    return best, study
