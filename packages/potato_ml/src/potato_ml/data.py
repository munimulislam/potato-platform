"""
@File - data.py
Loads a task's rows from the DB
"""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
from psycopg import sql

from potato_ml.tasks import Task


@dataclass(frozen=True)
class TaskData:
    task: Task
    frame: pd.DataFrame

    @property
    def X(self) -> pd.DataFrame:
        return self.frame[self.task.features]

    @property
    def y(self) -> np.ndarray:
        return self.frame[self.task.target].to_numpy(dtype=float)

    def subset(self, rows: np.ndarray) -> "TaskData":
        return TaskData(self.task, self.frame.iloc[rows].reset_index(drop=True))

    def fingerprint(self) -> dict[str, Any]:
        rows_hash = (
            pd.util.hash_pandas_object(self.frame, index=False).to_numpy().tobytes()
        )
        years = self.frame["year"].dropna()
        return {
            "n_rows": int(len(self.frame)),
            "n_varieties": int(self.frame[self.task.group_col].nunique()),
            "year_min": int(years.min()) if len(years) else -1,
            "year_max": int(years.max()) if len(years) else -1,
            "data_hash": hashlib.sha256(rows_hash).hexdigest()[:16],
        }


def _env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} (see the docstring of potato_ml/data.py)")
    return value


def _password() -> str:
    if value := os.environ.get("ML_PASSWORD"):
        return value
    if path := os.environ.get("ML_PASSWORD_FILE"):
        return Path(path).read_text(encoding="utf-8").strip()
    raise RuntimeError("Set ML_PASSWORD")


def connect() -> psycopg.Connection:
    return psycopg.connect(
        host=os.environ.get("DB_HOST"),
        port=int(os.environ.get("DB_PORT")),
        dbname=_env("DB_NAME"),
        user=os.environ.get("ML_USER"),
        password=_password(),
    )


def load(task: Task) -> TaskData:
    columns = list(
        dict.fromkeys(
            [
                *task.keys,
                "year",
                task.group_col,
                task.env_col,
                *task.features,
                task.target,
            ]
        )
    )

    schema, table = task.table.split(".")

    stmt = sql.SQL(
        "SELECT {cols} FROM {tbl} WHERE {target} IS NOT NULL ORDER BY {order}"
    ).format(
        cols=sql.SQL(", ").join(map(sql.Identifier, columns)),
        tbl=sql.Identifier(schema, table),
        target=sql.Identifier(task.target),
        # Fixed row order: the same data always gives the same folds and the same hash
        order=sql.SQL(", ").join(map(sql.Identifier, task.keys)),
    )

    with connect() as conn, conn.cursor() as cur:
        cur.execute(stmt)
        frame = pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])

    if frame.empty:
        raise ValueError(f"{task.table} has no rows with {task.target}")

    for c in [*task.numeric, task.target]:
        frame[c] = pd.to_numeric(frame[c], errors="coerce").astype("float64")

    frame["year"] = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")

    for c in dict.fromkeys([*task.keys, task.group_col, task.env_col]):
        frame[c] = frame[c].astype(str)

    for c in task.categorical:
        frame[c] = frame[c].astype(object).where(frame[c].notna(), np.nan)

    return TaskData(task, frame)
