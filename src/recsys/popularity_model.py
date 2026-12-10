"""Standalone inference code, bundled with the trained ordering in MLflow."""

from pathlib import Path

import pandas as pd


class TopPopular:
    def __init__(self, items: list[str]) -> None:
        self.items = items

    @classmethod
    def load(cls, path: str | Path) -> "TopPopular":
        return cls(pd.read_parquet(path, columns=["parent_asin"]).parent_asin.tolist())

    def rank(self, limit: int) -> list[str]:
        if limit < 0:
            raise ValueError("limit must be non-negative")
        return self.items[:limit]

    def predict(self, data: pd.DataFrame) -> pd.DataFrame:
        """One query for the shared, unfiltered ranking."""
        if list(data.columns) != ["limit"] or len(data) != 1:
            raise ValueError("Expected one row with a limit column")
        return pd.DataFrame({"parent_asin": self.rank(data["limit"].iloc[0])})


def _load_pyfunc(data_path: str) -> TopPopular:
    return TopPopular.load(data_path)
