"""Explicit selection of model implementations by CLI name."""

from collections.abc import Collection
from pathlib import Path
from typing import Protocol

import pandas as pd

from recsys.models.item_knn import ItemKNN
from recsys.models.logistic_ranker import LogisticRanker
from recsys.models.top_popular import TopPopular


class CandidateRanker(Protocol):
    def rank(self, limit: int, *, history: Collection[str]) -> list[str]:
        """Rank up to limit distinct candidates from the fitted catalog."""
        ...


class ModelLoader(Protocol):
    def load(self, path: Path) -> CandidateRanker: ...


class ModelState(Protocol):
    def save(self, path: Path) -> None: ...


class PairModel(ModelLoader, Protocol):
    def fit(self, train: pd.DataFrame, catalog: pd.Series) -> ModelState: ...


# Models that can be fitted using only the interaction pairs and catalog.
PAIR_MODELS: dict[str, PairModel] = {"TopPopular": TopPopular, "ItemKNN": ItemKNN}
MODELS: dict[str, ModelLoader] = {
    **PAIR_MODELS,
    "LogisticRanker": LogisticRanker,
}
