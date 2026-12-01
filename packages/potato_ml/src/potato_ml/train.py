"""
@File - train.py
Production training for a task: grouped-CV evaluation, final fit on all rows, MLflow run,
registry version.

    python -m potato_ml.train --task oa                          # evaluate + log, not registered
    python -m potato_ml.train --task oa --tune 40 --register     # tune, register as @challenger
    python -m potato_ml.train --task oa --register --promote     # and serve it (@champion)
    python -m potato_ml.train --task oa --model ridge            # a named model instead of the winner
"""

import argparse
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature

from potato_ml import tracking
from potato_ml.data import TaskData, load
from potato_ml.evaluate import cross_validate, group_folds
from potato_ml.models import MODELS, build
from potato_ml.tasks import RANDOM_STATE, TASKS, Task
from potato_ml.tuning import tune

N_SPLITS = 5
SAMPLE_N = 200  # SHAP background in SolanumAI and the signature sample
CHALLENGER, CHAMPION = "challenger", "champion"  # SolanumAI serves @champion
AUTO = "auto"


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    experiment_id: str
    model: str
    version: str | None  # registry version, when registered
    metrics: dict[str, float]
    params: dict[str, Any]


def resolve_model(task: Task, requested: str = AUTO) -> tuple[str, str]:
    """(model, where the choice came from). "auto" = the winner of the latest finished
    <task>/model_selection run; there is no fallback model."""
    if requested != AUTO:
        name, source = requested, "named explicitly"
    else:
        chosen = tracking.selected_model(task)
        if chosen is None:
            raise RuntimeError(
                f"no finished {task.name}/model_selection run in MLflow: run "
                f"potato_ml.experiments.{task.name}.model_selection first, or pass --model <name>"
            )
        name, source = chosen[0], f"model_selection run {chosen[1]}"

    if name.startswith("baseline_"):
        raise ValueError(
            f"{name} won model selection: a baseline should never win; check the data first"
        )
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return name, source


def _sample(data: TaskData):
    complete = data.X[data.X.notna().all(axis=1)]
    pool = complete if len(complete) else data.X
    return pool.sample(
        n=min(SAMPLE_N, len(pool)), random_state=RANDOM_STATE
    ).reset_index(drop=True)


def _schema(data: TaskData, model: str, params: dict[str, Any]) -> dict[str, Any]:
    task = data.task
    return {
        "task": task.name,
        "target": task.target,
        "features": {  # SolanumAI reads these three keys
            "numeric": list(task.numeric),
            "categorical": list(task.categorical),
            "feature_cols_order": task.features,
        },
        "training_data": {"source": f"postgres:{task.table}", **data.fingerprint()},
        "model": model,
        "params": params,
        "cv": {"n_splits": N_SPLITS, "group": task.group_col},
    }


def train(
    data: TaskData,
    *,
    model: str = AUTO,
    n_trials: int = 0,
    register: bool = False,
    source: str = "cli",
    tags: dict[str, str] | None = None,
) -> TrainResult:
    task = data.task
    tracking.wait_until_ready()  # a fresh MLflow drops requests until its migrations finish
    name, chosen_by = resolve_model(task, model)
    params: dict[str, Any] = {}  # the model's defaults, unless tuned below

    with tracking.run(
        f"{task.name}/production",
        f"{name}_prod",
        source=source,
        tags={"task": task.name, "model": name, **(tags or {})},
    ) as run:
        mlflow.log_param("model.selected_by", chosen_by)

        if n_trials:
            # Tuning and the evaluation below use the same folds, so these CV numbers are
            # optimistic. Unbiased (nested CV) numbers come from experiments/oa/tuning.py.
            baseline = MODELS[name].baseline_trial
            params, study = tune(
                data,
                name,
                n_trials,
                n_splits=N_SPLITS,
                seed_trials=[baseline] if baseline else (),
            )
            mlflow.log_param("tuning.n_trials", n_trials)
            tracking.log_json(params, "tuning/best_params.json")
            tracking.log_table(study.trials_dataframe(), "tuning/trials.csv")

        preds = cross_validate(
            data, lambda _train: build(name, task, params), group_folds(data, N_SPLITS)
        )
        metrics = tracking.log_evaluation(
            data,
            preds,
            {
                "model": name,
                "cv.n_splits": N_SPLITS,
                "cv.group": task.group_col,
                **{f"param.{k}": v for k, v in params.items()},
            },
        )

        fitted = build(name, task, params).fit(data.X, data.y)
        sample = _sample(data)
        tracking.log_table(sample, "explainer/sample.csv")  # SolanumAI reads this path
        tracking.log_json(
            _schema(data, name, params), "model_schema.json"
        )  # and this one

        with (
            tempfile.TemporaryDirectory() as tmp
        ):  # the exact training rows, for reproducing this model
            path = Path(tmp) / "training_data.parquet"
            data.frame.to_parquet(path, index=False)
            mlflow.log_artifact(str(path), artifact_path="data")

        info = mlflow.sklearn.log_model(
            sk_model=fitted,
            name="model",
            signature=infer_signature(sample, fitted.predict(sample)),
            input_example=sample.head(5),
            registered_model_name=task.registered_name if register else None,
            serialization_format="cloudpickle",
        )
        version = str(info.registered_model_version) if register else None
        if version:
            tracking.client().set_registered_model_alias(
                task.registered_name, CHALLENGER, version
            )

        return TrainResult(
            run.info.run_id, run.info.experiment_id, name, version, metrics, params
        )


def promote(task: Task, version: str, alias: str = CHAMPION) -> None:
    """Serve a version: SolanumAI loads <registered_name>@champion."""
    tracking.client().set_registered_model_alias(
        task.registered_name, alias, str(version)
    )


def alias_metric(
    task: Task, alias: str = CHAMPION, metric: str = "rmse"
) -> float | None:
    """A metric of the run behind an alias; None if there is no such model or alias yet."""
    c = tracking.client()
    try:
        version = c.get_model_version_by_alias(task.registered_name, alias)
    except MlflowException:
        return None
    logged = c.get_run(version.run_id).data.metrics
    return logged.get(
        metric, logged.get(f"{metric}_all")
    )  # runs before this refactor logged rmse_all


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Train, evaluate and (optionally) register a task's model"
    )
    ap.add_argument("--task", choices=sorted(TASKS), default="oa")
    ap.add_argument(
        "--model",
        default=AUTO,
        help="'auto' (default) = the winner of the latest model selection",
    )
    ap.add_argument(
        "--tune", type=int, default=0, metavar="N_TRIALS", help="tune with Optuna first"
    )
    ap.add_argument(
        "--register", action="store_true", help="register as a new version @challenger"
    )
    ap.add_argument(
        "--promote",
        action="store_true",
        help="also move @champion to it (SolanumAI serves it)",
    )
    args = ap.parse_args()
    if args.promote and not args.register:
        ap.error("--promote needs --register")

    task = TASKS[args.task]
    result = train(
        load(task), model=args.model, n_trials=args.tune, register=args.register
    )
    m = result.metrics
    print(
        f"{task.name}: {result.model} | rmse {m['rmse']:.3f} ± {m['rmse_se']:.3f}, "
        f"variety Spearman {m['spearman_variety']:.3f} | MLflow run {result.run_id}"
    )

    if result.version:
        print(f"registered {task.registered_name} v{result.version} @{CHALLENGER}")
        if args.promote:
            promote(task, result.version)
            print(
                f"moved @{CHAMPION} to v{result.version}: restart SolanumAI to load it"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
