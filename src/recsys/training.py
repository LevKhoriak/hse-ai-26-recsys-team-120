"""Bind experiment-specific inputs to model training, leaving inference standalone."""

from collections.abc import Callable
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

from recsys.data.folds import PAIR
from recsys.data.load import read_meta
from recsys.experiment_config import ExperimentConfig, LogisticConfig
from recsys.model_selection import PAIR_MODELS
from recsys.models.logistic_ranker import LogisticRanker

FitAndSave = Callable[[pd.DataFrame, pd.Series, int, Path], None]


def prepare_training(config: ExperimentConfig) -> tuple[FitAndSave, dict[str, object]]:
    options: dict[str, object] = {"name": config.model}
    if config.model != "LogisticRanker":

        def fit_default(
            train: pd.DataFrame, catalog: pd.Series, year: int, path: Path
        ) -> None:
            PAIR_MODELS[config.model].fit(train[PAIR], catalog).save(path)

        return fit_default, options

    logistic = config.logistic or LogisticConfig()
    options.update(features=logistic.features, c=logistic.c, titles=None)
    titles = None
    if logistic.features == "title":
        columns = ["parent_asin", "title"]
        if logistic.titles is None:
            load_dotenv(".env", override=False)
            meta = read_meta(config.category, columns=columns)
        else:
            meta = pd.read_parquet(logistic.titles, columns=columns)
            options["titles"] = str(logistic.titles.resolve())
        titles = meta.set_index("parent_asin")["title"]
        if not titles.index.is_unique:
            raise ValueError("Item titles must contain one row per parent_asin")

    def fit_logistic(
        train: pd.DataFrame, catalog: pd.Series, year: int, path: Path
    ) -> None:
        LogisticRanker.fit(
            train,
            catalog,
            label_year=year - 1,
            titles=titles,
            c=logistic.c,
        ).save(path)

    return fit_logistic, options
