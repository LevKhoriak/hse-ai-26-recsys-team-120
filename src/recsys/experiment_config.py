"""TOML configuration for a local yearly evaluation experiment."""

import tomllib
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from recsys.model_selection import MODELS


@dataclass(frozen=True)
class LogisticConfig:
    features: str = "title"
    c: float = 1.0
    titles: Path | None = None

    def __post_init__(self) -> None:
        if self.features not in ("popularity", "title"):
            raise ValueError("[model].features must be 'popularity' or 'title'")
        if type(self.c) not in (int, float) or not isfinite(self.c) or self.c <= 0:
            raise ValueError("[model].c must be a positive finite number")
        if self.titles is not None and self.features != "title":
            raise ValueError("[model].titles requires features = 'title'")


@dataclass(frozen=True)
class ExperimentConfig:
    category: str = "Amazon_Fashion"
    years: tuple[int, ...] = (2022,)
    model: str = "TopPopular"
    runs_dir: Path = Path("data/runs")
    reviews: Path | None = None
    logistic: LogisticConfig | None = None

    def __post_init__(self) -> None:
        if not self.category.strip():
            raise ValueError("category must not be empty")
        if self.model not in MODELS:
            raise ValueError(
                f"unknown model {self.model!r}; choose from {', '.join(MODELS)}"
            )
        if self.logistic is not None and self.model != "LogisticRanker":
            raise ValueError("[model] supports only the name field for this model")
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
    if not isinstance(model, dict):
        raise ValueError("[model] must be a table")
    name = model.get("name", "TopPopular")
    for key, value in [*data.items(), ("model.name", name)]:
        if key not in {"model", "years"} and not isinstance(value, str):
            raise ValueError(f"{key} must be a string")
    years = data.get("years", [2022])
    if not isinstance(years, list):
        raise ValueError("years must be an array, e.g. [2022]")
    logistic = None
    if name == "LogisticRanker":
        if model.keys() - {"name", "features", "c", "titles"}:
            raise ValueError(
                "[model] supports name, features, c and titles for LogisticRanker"
            )
        if "titles" in model and not isinstance(model["titles"], str):
            raise ValueError("[model].titles must be a path string")
        logistic = LogisticConfig(
            features=model.get("features", "title"),
            c=model.get("c", 1.0),
            titles=Path(model["titles"]) if "titles" in model else None,
        )
    elif model.keys() - {"name"}:
        raise ValueError("[model] supports only the name field for this model")
    return ExperimentConfig(
        category=data.get("category", "Amazon_Fashion"),
        years=tuple(years),
        model=name,
        runs_dir=Path(data.get("runs_dir", "data/runs")),
        reviews=Path(data["reviews"]) if "reviews" in data else None,
        logistic=logistic,
    )
