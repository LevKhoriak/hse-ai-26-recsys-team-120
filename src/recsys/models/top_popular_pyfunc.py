"""Translate the MLflow prediction interface into TopPopular's rank call."""

import pandas as pd

from .top_popular import TopPopular


class _Predictor:
    def __init__(self, ranker: TopPopular) -> None:
        self._ranker = ranker

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        if list(data.columns) != ["limit"] or len(data) != 1:
            raise ValueError("Expected one row with a limit column")
        return pd.DataFrame({"parent_asin": self._ranker.rank(data["limit"].iloc[0])})


def _load_pyfunc(data_path: str) -> _Predictor:
    return _Predictor(TopPopular.load(data_path))
