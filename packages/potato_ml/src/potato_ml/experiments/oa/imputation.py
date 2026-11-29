"""
OA imputation strategy experiment
"""

import pandas as pd
from potato_ml import TASKS, tracking
from potato_ml.data import load
from potato_ml.evaluate import group_folds
from potato_ml.models import build

EXPERIMENT = "oa/imputation"
STRATEGIES = [
    ("median", False),
    ("median", True),
    ("mean", False),
    ("knn", False),
    ("iterative", False),
]
COMPARED = ["ridge", "rf", "xgb"]  # demo run: "svr" off (slow); put back for the paper


def main() -> int:
    task = TASKS["oa"]
    data = load(task)
    folds = group_folds(data)
    variants = [
        (m, {"impute": i, "missing_flags": f}) for m in COMPARED for i, f in STRATEGIES
    ]
    variants.append(("xgb", {"impute": "none"}))  # native missing-value handling
    rows = []

    with tracking.run(EXPERIMENT, "imputation", source="experiment"):
        for name, options in variants:
            label = f"{name}:{options['impute']}" + (
                "+flags" if options.get("missing_flags") else ""
            )
            scores = tracking.logged_cv(
                data,
                lambda _train, n=name, o=options: build(n, task, preprocess=o),
                folds,
                experiment=EXPERIMENT,
                name=label,
                params={
                    "model": name,
                    **{f"preprocess.{k}": v for k, v in options.items()},
                },
            )
            rows.append({"variant": label, **scores})

        table = pd.DataFrame(rows).sort_values("rmse")
        tracking.log_table(table, "summary.csv")

    print(
        table[["variant", "rmse", "rmse_se", "spearman_variety"]].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
