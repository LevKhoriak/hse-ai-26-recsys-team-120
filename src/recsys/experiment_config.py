"""TOML configuration for a local yearly evaluation experiment."""

import tomllib
from dataclasses import dataclass
from pathlib import Path

from recsys.model_selection import MODELS


@dataclass(frozen=True)
class ExperimentConfig:
    category: str = "Amazon_Fashion"
    years: tuple[int, ...] = (2022,)
    model: str = "TopPopular"
    runs_dir: Path = Path("data/runs")
    reviews: Path | None = None

    def __post_init__(self) -> None:
        if not self.category.strip():
            raise ValueError("category must not be empty")
        if self.model not in MODELS:
            raise ValueError(
                f"unknown model {self.model!r}; choose from {', '.join(MODELS)}"
            )
        if not self.years or any(
            type(y) is not int or not 1970 <= y <= 2261 for y in self.years
        ):
            raise ValueError(
                "years must be a non-empty list of calendar years (1970–2261)"
            )
        if len(set(self.years)) != len(self.years):
            raise ValueError("years must not contain duplicates")


def load_config(path: Path) -> ExperimentConfig:
    with path.open("rb") as stream:
        data = tomllib.load(stream)
    unknown = data.keys() - {"category", "years", "model", "runs_dir", "reviews"}
    if unknown:
        raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
    model = data.get("model", {})
    if not isinstance(model, dict) or model.keys() - {"name"}:
        raise ValueError("[model] supports only the name field")
    for key, value in [*data.items(), ("model.name", model.get("name", "TopPopular"))]:
        if key not in {"model", "years"} and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
    years = data.get("years", [2022])
    if not isinstance(years, list):
        raise ValueError("years must be an array, e.g. [2022]")
    return ExperimentConfig(
        category=data.get("category", "Amazon_Fashion"),
        years=tuple(years),
        model=model.get("name", "TopPopular"),
        runs_dir=Path(data.get("runs_dir", "data/runs")),
        reviews=Path(data["reviews"]) if "reviews" in data else None,
    )
