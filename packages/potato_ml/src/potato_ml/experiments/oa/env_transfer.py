"""
OA environment transfer experiment, with the winner of the latest model selection:
  A  one model for both environments (grouped CV)
  B  one model per environment, CV within it
  C  train on one environment, test on the other: unseen varieties in an unseen environment
"""

import itertools

import numpy as np
import pandas as pd
from potato_ml import TASKS, tracking
from potato_ml.data import load
from potato_ml.evaluate import group_folds
from potato_ml.models import build
from potato_ml.train import resolve_model

EXPERIMENT = "oa/env_transfer"


def main() -> int:
    task = TASKS["oa"]
    data = load(task)
    env = data.frame[task.env_col].to_numpy()
    model, chosen_by = resolve_model(task)
    print(f"model: {model} ({chosen_by})")
    make = lambda _train: build(model, task)  # noqa: E731
    folds = group_folds(data)
    rows = []

    def record(design, d, design_folds, **cv_options):
        scores = tracking.logged_cv(
            d,
            make,
            design_folds,
            experiment=EXPERIMENT,
            name=design,
            params={"model": model, "design": design},
            **cv_options,
        )
        rows.append({"design": design, **scores})

    with tracking.run(EXPERIMENT, "env_transfer", source="experiment"):
        record("A_global", data, folds)
        for e in sorted(set(env)):
            within = data.subset(np.flatnonzero(env == e))
            record(f"B_{e}_only", within, group_folds(within))
        for train_env, test_env in itertools.permutations(sorted(set(env)), 2):
            record(
                f"C_{train_env}_to_{test_env}",
                data,
                folds,
                train_rows=env == train_env,
                test_rows=env == test_env,
            )

        table = pd.DataFrame(rows)
        tracking.log_table(table, "summary.csv")

    print(
        table[["design", "rmse", "rmse_se", "r2", "spearman_variety"]].to_string(
            index=False
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
