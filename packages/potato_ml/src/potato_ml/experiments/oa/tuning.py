"""
OA tuning with nested CV experiment: the outer 5 folds score the model, and inside each training
part, Optuna tunes it on an inner 3-fold CV. So the score never sees data that chose the settings.

    python -m potato_ml.experiments.oa.tuning              # the winner of the latest model selection
    python -m potato_ml.experiments.oa.tuning --model svr  # a named model
"""

import argparse
import itertools

from potato_ml import TASKS, tracking
from potato_ml.data import TaskData, load
from potato_ml.evaluate import cross_validate, group_folds
from potato_ml.models import MODELS, build
from potato_ml.tasks import RANDOM_STATE
from potato_ml.train import AUTO, resolve_model
from potato_ml.tuning import tune

EXPERIMENT = "oa/tuning"
OUTER, INNER, TRIALS_PER_FOLD = 5, 3, 20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=AUTO, help="'auto' (default) = the winner of the latest model selection")
    task = TASKS["oa"]
    model, chosen_by = resolve_model(task, ap.parse_args().model)
    if MODELS[model].space is None:
        raise SystemExit(f"{model} has no search space in models.py")
    print(f"tuning {model} ({chosen_by})")

    data = load(task)
    baseline = MODELS[model].baseline_trial
    seeds = itertools.count(RANDOM_STATE)  # a different sampler seed per outer fold
    best_by_fold: list[dict] = []

    def tuned_model(train: TaskData):
        params, _ = tune(
            train,
            model,
            TRIALS_PER_FOLD,
            n_splits=INNER,
            seed=next(seeds),
            seed_trials=[baseline] if baseline else (),
        )
        best_by_fold.append(params)
        return build(model, task, params)

    with tracking.run(EXPERIMENT, model, source="experiment", tags={"model": model, "selected_by": chosen_by}):
        preds = cross_validate(data, tuned_model, group_folds(data, OUTER))
        scores = tracking.log_evaluation(
            data,
            preds,
            {
                "model": model,
                "cv.outer": OUTER,
                "cv.inner": INNER,
                "tuning.trials_per_fold": TRIALS_PER_FOLD,
            },
        )
        tracking.log_json(best_by_fold, "best_params_by_fold.json")

    print(f"{model}: rmse {scores['rmse']:.3f} ± {scores['rmse_se']:.3f} (nested CV)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
