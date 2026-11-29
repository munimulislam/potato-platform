"""
ML pipeline, orchestrated by Dagster.

  ml/<task>/training_data   refreshed after dbt rebuilds int_trials; checks the data
  ml/<task>/model           weekly schedule (off by default) or manual: CV, final fit, MLflow
                            run, registry version @challenger
                            check: not worse than the version SolanumAI serves (@champion)
  job promote_<task>_model  manual: moves @champion to a chosen version

Promotion is never automatic.
"""

import os

import dagster as dg
from dagster_dbt import get_asset_key_for_model
from potato_ml import TASKS, Task
from potato_ml.data import load
from potato_ml.train import CHAMPION, alias_metric, promote, train

from potato_pipeline.defs.transform.assets import dbt_models

INT_TRIALS = get_asset_key_for_model([dbt_models], "int_trials")
MIN_ROWS = 200
MIN_VARIETIES = 50
RMSE_TOLERANCE = 0.02
MLFLOW_UI_URL = os.environ.get("MLFLOW_UI_URL", "http://localhost:5000")  # links in the Dagster UI


class TrainConfig(dg.Config):
    model: str = "auto"  # "auto" = the winner of the latest model selection, or a model name
    n_trials: int = 40  # tuned by default: there are no stored settings to fall back on
    register: bool = True


class PromoteConfig(dg.Config):
    version: str  # the registry version to serve


def ml_assets(task: Task) -> dict[str, list]:
    data_key = dg.AssetKey(["ml", task.name, "training_data"])
    model_key = dg.AssetKey(["ml", task.name, "model"])

    @dg.asset(
        key=data_key,
        deps=[INT_TRIALS],
        group_name="ml",
        kinds={"postgres"},
        automation_condition=dg.AutomationCondition.eager(),
        check_specs=[
            dg.AssetCheckSpec("enough_rows", asset=data_key, blocking=True),
            dg.AssetCheckSpec("enough_varieties", asset=data_key, blocking=True),
            dg.AssetCheckSpec("two_environments", asset=data_key, blocking=True),
        ],
    )
    def training_data() -> dg.MaterializeResult:
        data = load(task)
        fp = data.fingerprint()
        envs = sorted(data.frame[task.env_col].dropna().unique())
        return dg.MaterializeResult(
            metadata={**fp, "environments": ", ".join(envs)},
            check_results=[
                dg.AssetCheckResult(
                    check_name="enough_rows",
                    passed=fp["n_rows"] >= MIN_ROWS,
                    metadata={"n_rows": fp["n_rows"], "minimum": MIN_ROWS},
                ),
                dg.AssetCheckResult(
                    check_name="enough_varieties",
                    passed=fp["n_varieties"] >= MIN_VARIETIES,
                    metadata={
                        "n_varieties": fp["n_varieties"],
                        "minimum": MIN_VARIETIES,
                    },
                ),
                dg.AssetCheckResult(
                    check_name="two_environments",
                    passed=len(envs) >= 2,
                    metadata={"found": ", ".join(envs)},
                ),
            ],
        )

    @dg.asset(
        key=model_key,
        deps=[data_key],
        group_name="ml",
        kinds={"python", "mlflow"},
        check_specs=[dg.AssetCheckSpec("not_worse_than_champion", asset=model_key)],
    )
    def model(
        context: dg.AssetExecutionContext, config: TrainConfig
    ) -> dg.MaterializeResult:
        champion = alias_metric(task, CHAMPION)
        result = train(
            load(task),
            model=config.model,
            n_trials=config.n_trials,
            register=config.register,
            source="dagster",
            tags={"dagster_run_id": context.run_id},
        )
        m = result.metrics
        passed = champion is None or m["rmse"] <= champion * (1 + RMSE_TOLERANCE)
        return dg.MaterializeResult(
            metadata={
                "rmse": m["rmse"],
                "rmse_se": m["rmse_se"],
                "rmse_ne": m.get("rmse__ne", float("nan")),
                "rmse_med": m.get("rmse__med", float("nan")),
                "model": result.model,
                "spearman_variety": m["spearman_variety"],
                "registered_version": result.version or "not registered",
                "mlflow_run": dg.MetadataValue.url(
                    f"{MLFLOW_UI_URL}/#/experiments/{result.experiment_id}/runs/{result.run_id}"
                ),
            },
            check_results=[
                dg.AssetCheckResult(
                    check_name="not_worse_than_champion",
                    passed=passed,
                    severity=dg.AssetCheckSeverity.WARN,
                    metadata={
                        "challenger_rmse": m["rmse"],
                        "champion_rmse": (
                            champion if champion is not None else "no champion yet"
                        ),
                    },
                )
            ],
        )

    train_job = dg.define_asset_job(
        f"train_{task.name}_model",
        selection=dg.AssetSelection.assets(data_key, model_key),
        tags={"cpu_heavy": "ml"},  # with dagster.yaml: never two heavy runs at once
    )
    weekly = dg.ScheduleDefinition(
        name=f"weekly_{task.name}_training",
        job=train_job,
        cron_schedule="0 2 * * 0",
        execution_timezone="Europe/Dublin",
        default_status=dg.DefaultScheduleStatus.STOPPED,  # switch on in the UI when wanted
    )

    @dg.op(name=f"promote_{task.name}_model_op")
    def promote_op(context: dg.OpExecutionContext, config: PromoteConfig) -> None:
        promote(task, config.version)
        context.log.info(
            f"{task.registered_name} v{config.version} is now @{CHAMPION}; "
            "restart SolanumAI to load it"
        )

    @dg.job(name=f"promote_{task.name}_model")
    def promote_job():
        promote_op()

    return {
        "assets": [training_data, model],
        "jobs": [train_job, promote_job],
        "schedules": [weekly],
    }


@dg.definitions
def definitions() -> dg.Definitions:
    parts = [ml_assets(t) for t in TASKS.values()]
    return dg.Definitions(
        assets=[a for p in parts for a in p["assets"]],
        jobs=[j for p in parts for j in p["jobs"]],
        schedules=[s for p in parts for s in p["schedules"]],
    )
