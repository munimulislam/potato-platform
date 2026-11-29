"""
OA global explanation experiment: SHAP importance of the model SolanumAI serves
(<registered_name>@champion), on all plots. Run it after the production model is promoted.

SHAP values of one-hot columns are summed back to their feature (env_type), then averaged
as |SHAP| overall and per environment. Tree models use the exact TreeExplainer; other models
get the explainer SHAP picks for them (linear for ridge, permutation otherwise: slower).
"""

import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
import shap
from potato_ml import TASKS, Task, tracking
from potato_ml.data import load
from potato_ml.tasks import RANDOM_STATE
from potato_ml.train import CHAMPION

EXPERIMENT = "oa/xai"
BACKGROUND_N = 200  # reference rows for the non-tree explainers


def _original(encoded: str, task: Task) -> str:
    rest = encoded.split("__", 1)[-1]  # drop the "num__" / "cat__" prefix
    if rest in task.numeric:
        return rest
    return next((c for c in task.categorical if rest.startswith(f"{c}_")), rest)


def main() -> int:
    task = TASKS["oa"]
    data = load(task)

    client = tracking.client()  # also points mlflow at MLFLOW_TRACKING_URI
    version = client.get_model_version_by_alias(task.registered_name, CHAMPION)
    model_name = client.get_run(version.run_id).data.tags.get("model", "unknown")
    model = mlflow.sklearn.load_model(f"models:/{task.registered_name}/{version.version}")
    print(f"explaining {task.registered_name} v{version.version} ({model_name})")

    pre, est = model.named_steps["pre"], model.named_steps["est"]
    encoded = pre.transform(data.X)
    names = list(pre.get_feature_names_out())

    if hasattr(est, "feature_importances_"):  # xgb, lgbm, rf
        values = shap.TreeExplainer(est).shap_values(encoded)
    else:
        background = shap.sample(encoded, BACKGROUND_N, random_state=RANDOM_STATE)
        values = shap.Explainer(est, background)(encoded).values

    signed = (
        pd.DataFrame(values, columns=names)
        .T.groupby([_original(n, task) for n in names])
        .sum()
        .T
    )
    env = data.frame[task.env_col].to_numpy()
    importance = pd.DataFrame(
        {
            "overall": signed.abs().mean(),
            **{e: signed[env == e].abs().mean() for e in sorted(set(env))},
        }
    ).sort_values("overall", ascending=False)

    fig, ax = plt.subplots(figsize=(7, 0.4 * len(importance) + 1))
    importance.plot.barh(ax=ax)
    ax.invert_yaxis()
    ax.set_xlabel("mean |SHAP| (score points)")
    ax.set_title(f"{task.registered_name} v{version.version} ({model_name})")
    fig.tight_layout()

    with tracking.run(
        EXPERIMENT,
        "global_shap",
        source="experiment",
        tags={"model": model_name, "model_version": str(version.version)},
    ):
        tracking.log_table(importance.reset_index(names="feature"), "importance.csv")
        mlflow.log_figure(fig, "importance.png")

    print(importance.round(3).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
