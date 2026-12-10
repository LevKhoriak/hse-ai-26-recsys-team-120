"""ItemKNN: recommend items similar to the items in the user's history."""

from collections.abc import Collection
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from recsys.models.top_popular import TopPopular

NEIGHBORS = 100


class ItemKNN:
    def __init__(self, neighbors: pd.DataFrame, popular: TopPopular) -> None:
        self._neighbors = neighbors
        self._popular = popular
        self._similar: dict[str, list[tuple[str, float]]] = {}

        for item, neighbor, score in zip(
            neighbors["item"], neighbors["neighbor"], neighbors["score"], strict=False
        ):
            self._similar.setdefault(item, []).append((neighbor, score))

    @classmethod
    def fit(cls, train: pd.DataFrame, catalog: pd.Series) -> "ItemKNN":
        users = train["user_id"].astype("category")
        items = train["parent_asin"].astype("category")
        rows = users.cat.codes.to_numpy()
        cols = items.cat.codes.to_numpy()

        ones = np.ones(len(train), dtype=np.float32)
        matrix = csr_matrix((ones, (rows, cols)))

        common = (matrix.T @ matrix).tocoo()
        counts = np.asarray(matrix.sum(axis=0)).ravel()

        pairs = pd.DataFrame({"i": common.row, "j": common.col, "common": common.data})
        pairs = pairs[pairs["i"] != pairs["j"]]

        pairs["score"] = pairs["common"] / np.sqrt(
            counts[pairs["i"]] * counts[pairs["j"]]
        )

        pairs = pairs.sort_values(["i", "score"], ascending=[True, False])
        pairs = pairs.groupby("i").head(NEIGHBORS)

        names = items.cat.categories

        neighbors = pd.DataFrame(
            {
                "item": names[pairs["i"]],
                "neighbor": names[pairs["j"]],
                "score": pairs["score"].to_numpy(),
            }
        )

        return cls(neighbors, TopPopular.fit(train, catalog))

    @classmethod
    def load(cls, path: str | Path) -> "ItemKNN":
        path = Path(path)

        neighbors = pd.read_parquet(path)
        popular = TopPopular.load(path.with_name("popular.parquet"))

        return cls(neighbors, popular)

    def save(self, path: Path) -> None:
        self._neighbors.to_parquet(path, index=False)
        self._popular.save(path.with_name("popular.parquet"))

    def rank(self, limit: int, *, history: Collection[str] = ()) -> list[str]:
        scores: dict[str, float] = {}

        for item in history:
            for neighbor, score in self._similar.get(item, []):
                scores[neighbor] = scores.get(neighbor, 0) + score

        result = sorted(scores, key=lambda item: (-scores[item], item))[:limit]

        if len(result) < limit:
            chosen = set(result)

            for item in self._popular.rank(limit + len(result)):
                if item not in chosen:
                    result.append(item)
                    chosen.add(item)

                if len(result) == limit:
                    break

        return result
