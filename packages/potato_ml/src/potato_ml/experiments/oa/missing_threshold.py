"""
OA missing-data threshold experiment: drop training plots missing more than a fraction of the
numeric traits (test plots are never dropped), for each model; pick the threshold with the
lowest RMSE averaged over models.
"""

import pandas as pd
from potato_ml import TASKS, tracking
from potato_ml.data import load
from potato_ml.evaluate import group_folds
from potato_ml.models import build

EXPERIMENT = "oa/missing_threshold"
THRESHOLDS = [i / 10 for i in range(1, 11)]
COMPARED = ["ridge", "rf", "knn", "xgb", "lgbm"]  # demo run: "svr" off (slow); put back for the paper


def main() -> int:
    task = TASKS["oa"]
    data = load(task)
    folds = group_folds(data)
    rows = []

    with tracking.run(EXPERIMENT, "missing_threshold", source="experiment"):
        for threshold in THRESHOLDS:
            for name in COMPARED:
                scores = tracking.logged_cv(
                    data,
                    lambda _train, n=name: build(n, task),
                    folds,
                    experiment=EXPERIMENT,
                    name=f"{name}@{threshold:.1f}",
                    params={"model": name, "cv.max_train_missing": threshold},
                    max_train_missing=threshold,
                )
                rows.append({"model": name, "max_train_missing": threshold, **scores})

        table = pd.DataFrame(rows)
        by_threshold = table.groupby("max_train_missing")["rmse"].mean()
        tracking.log_table(table, "summary.csv")
        tracking.log_json(
            {
                "rule": "lowest rmse averaged over models",
                "selected": float(by_threshold.idxmin()),
            },
            "selected_threshold.json",
        )

    print(by_threshold.to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
