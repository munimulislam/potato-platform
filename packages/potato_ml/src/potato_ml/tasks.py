"""
@File - tasks.py
A Task says only what to predict. not the implementation details
"""

from dataclasses import dataclass

RANDOM_STATE = 42


@dataclass(frozen=True)
class Task:
    name: str
    target: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]
    leakage: tuple[str, ...]

    # MLflow registry name.
    registered_name: str
    group_col: str = "variety"
    env_col: str = "env_type"
    keys: tuple[str, ...] = ("experiment_name", "variety", "plot")
    table: str = "intermediate.int_trials"

    def __post_init__(self) -> None:
        leaked = {self.target, *self.leakage} & set(self.features)
        if leaked:
            raise ValueError(
                f"task {self.name}: target/leakage columns used as features: {sorted(leaked)}"
            )

    @property
    def features(self) -> list[str]:
        return [*self.numeric, *self.categorical]


OA = Task(
    name="oa",
    target="o_a_score",
    numeric=(
        "tubersize",
        "eveness",
        "appearance",
        "tubnumbers",
        "eyedepth",
        "uniformity",
        "ffscab",
        "ffdefects",
        "ffhollowh",
        "ff_irs",
    ),
    categorical=("env_type",),
    leakage=("o_a_score",),
    registered_name="oa_prod",
)

TASKS: dict[str, Task] = {t.name: t for t in (OA,)}
