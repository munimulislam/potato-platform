"""
@File - tracking.py
MLflow tracking params, the data fingerprint, metrics and the out-of-fold predictions.
"""

import math
import os
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import mlflow
import pandas as pd
from mlflow.artifacts import load_dict

from potato_ml.data import TaskData
from potato_ml.evaluate import Folds, MakeModel, cross_validate, fold_scores, summary
from potato_ml.tasks import Task


def client() -> mlflow.MlflowClient:
    uri = os.environ.get("MLFLOW_TRACKING_URI")
    if not uri:
        raise RuntimeError("Set MLFLOW_TRACKING_URI")
    mlflow.set_tracking_uri(uri)
    return mlflow.MlflowClient()


def wait_until_ready(timeout: float = 180, interval: float = 3) -> None:
    """Wait until the MLflow server answers /health. On a fresh database its first start
    runs migrations; a request sent before that is dropped, not answered."""
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    if not uri.startswith("http"):
        return  # a local file or database store: nothing to wait for
    deadline = time.monotonic() + timeout
    while True:
        try:
            with urllib.request.urlopen(f"{uri.rstrip('/')}/health", timeout=5):
                return
        except (urllib.error.URLError, OSError) as e:
            if time.monotonic() > deadline:
                raise RuntimeError(f"MLflow at {uri} not ready after {timeout:.0f}s: {e}") from e
            time.sleep(interval)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"  # e.g. inside a Docker image without .git: set GIT_SHA at build time


@contextmanager
def run(
    experiment: str,
    name: str,
    *,
    source: str,
    nested: bool = False,
    tags: dict[str, str] | None = None,
) -> Iterator[mlflow.ActiveRun]:
    mlflow_client = client()

    if not nested:  # a nested run belongs to its parent's experiment
        existing = mlflow_client.get_experiment_by_name(experiment)
        if existing is not None and existing.lifecycle_stage == "deleted":
            mlflow_client.restore_experiment(
                existing.experiment_id
            )  # a deleted name can't be reused
        mlflow.set_experiment(experiment)

    with mlflow.start_run(run_name=name, nested=nested) as active:
        mlflow.set_tags(
            {
                "source": source,
                "git_sha": os.environ.get("GIT_SHA") or _git_sha(),
                **(tags or {}),
            }
        )
        yield active


def log_table(df: pd.DataFrame, path: str) -> None:
    mlflow.log_text(df.to_csv(index=False), path)


def log_json(obj: Any, path: str) -> None:
    mlflow.log_dict(obj, path)


def log_evaluation(
    data: TaskData, preds: pd.DataFrame, params: dict[str, Any]
) -> dict[str, float]:
    """The standard record of one evaluated model. Returns the metrics it logged."""
    task = data.task
    mlflow.log_params(
        {**params, **{f"data.{k}": v for k, v in data.fingerprint().items()}}
    )
    scores = {
        **summary(preds, task.group_col),
        **summary(preds, task.group_col, by=task.env_col),
        **summary(preds, task.group_col, by="missing_band"),
    }
    mlflow.log_metrics({k: v for k, v in scores.items() if math.isfinite(v)})
    log_table(
        preds, "cv/oof_predictions.csv"
    )  # every metric can be recomputed from this
    log_table(
        fold_scores(preds, task.group_col, by=task.env_col),
        "cv/fold_metrics_by_env.csv",
    )
    return scores


def logged_cv(
    data: TaskData,
    make_model: MakeModel,
    folds: Folds,
    *,
    experiment: str,
    name: str,
    params: dict[str, Any],
    **cv_options: Any,
) -> dict[str, float]:
    """One nested run: cross-validate, log the standard record, return the metrics."""
    with run(
        experiment,
        name,
        source="experiment",
        nested=True,
        tags={"model": str(params.get("model", name))},
    ):
        preds = cross_validate(data, make_model, folds, **cv_options)
        return log_evaluation(data, preds, params)


def selected_model(task: Task) -> tuple[str, str] | None:
    """(model, run_id) chosen by the latest finished <task>/model_selection run, if there is one."""
    c = client()
    experiment = c.get_experiment_by_name(f"{task.name}/model_selection")
    if experiment is None:
        return None
    runs = c.search_runs(
        [experiment.experiment_id],
        filter_string="attributes.run_name = 'model_selection' AND attributes.status = 'FINISHED'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        return None
    chosen = load_dict(f"runs:/{runs[0].info.run_id}/selected_model.json")
    return str(chosen["selected"]), runs[0].info.run_id
