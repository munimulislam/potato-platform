"""
OA model selection (paper): every model with its default settings, 5-fold CV grouped by variety.
MLflow: experiment oa/model_selection, one nested run per model; summary.csv on the parent run.
"""

import pandas as pd
from potato_ml import TASKS, tracking
from potato_ml.data import load
from potato_ml.evaluate import group_folds
from potato_ml.models import build

EXPERIMENT = "oa/model_selection"
COMPARED = [
    "baseline_mean",
    "baseline_env_mean",
    "ridge",
    "knn",
    # "svr",  # demo run: off (slow); put back for the paper's full comparison
    "rf",
    "xgb",
    "lgbm",
]


def main() -> int:
    task = TASKS["oa"]
    data = load(task)
    folds = group_folds(data)
    rows = []

    with tracking.run(EXPERIMENT, "model_selection", source="experiment"):
        for name in COMPARED:
            scores = tracking.logged_cv(
                data,
                lambda _train, n=name: build(n, task),
                folds,
                experiment=EXPERIMENT,
                name=name,
                params={"model": name},
            )
            rows.append({"model": name, **scores})

        table = pd.DataFrame(rows).sort_values(
            ["rmse", "spearman_variety"], ascending=[True, False]
        )
        tracking.log_table(table, "summary.csv")
        tracking.log_json(
            {
                "rule": "lowest rmse, then highest variety Spearman",
                "selected": str(table.iloc[0]["model"]),
            },
            "selected_model.json",
        )

    print(
        table[
            ["model", "rmse", "rmse_se", "rmse__ne", "rmse__med", "spearman_variety"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
