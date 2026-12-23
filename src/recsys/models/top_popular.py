"""Fit, persist and rank by distinct training reviewers."""

from collections.abc import Collection
from pathlib import Path

import pandas as pd


class TopPopular:
    def __init__(self, ranking: pd.DataFrame) -> None:
        self._ranking = ranking
        self._items: list[str] = ranking["parent_asin"].tolist()

    @classmethod
    def fit(cls, train: pd.DataFrame, catalog: pd.Series) -> "TopPopular":
        counts = train.groupby("parent_asin")["user_id"].nunique()
        ranking = catalog.drop_duplicates().rename("parent_asin").to_frame()
        ranking["popularity"] = (
            ranking["parent_asin"].map(counts).fillna(0).astype("int64")
        )
        return cls(
            ranking.sort_values(["popularity", "parent_asin"], ascending=[False, True])
        )

    @classmethod
    def load(cls, path: str | Path) -> "TopPopular":
        return cls(pd.read_parquet(path))

    def save(self, path: Path) -> None:
        self._ranking.to_parquet(path, index=False)

    def rank(self, limit: int, *, history: Collection[str] = ()) -> list[str]:
        """Score globally; unlike personalized rankers, ignore query history."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        return self._items[:limit]
