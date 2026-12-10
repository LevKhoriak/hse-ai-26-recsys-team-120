"""Build and persist recommendations; never read evaluation targets."""

import argparse
from collections.abc import Collection
from pathlib import Path
from typing import Protocol

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from recsys.model_selection import MODELS
from recsys.serving import assemble

TOP_K = 100


class CandidateRanker(Protocol):
    def rank(self, limit: int, *, history: Collection[str]) -> list[str]:
        """Rank up to limit distinct candidates from the fitted catalog."""
        ...


def write_recommendations(
    fold: Path, model: CandidateRanker, *, fallback: CandidateRanker | None = None
) -> None:
    catalog = set(pd.read_parquet(fold / "catalog.parquet")["parent_asin"])
    users = pd.read_parquet(fold / "queries.parquet")["user_id"]
    train = pd.read_parquet(fold / "train.parquet")
    histories = (
        train.loc[train.user_id.isin(users)].groupby("user_id")["parent_asin"].agg(set)
    ).to_dict()

    def recommend(history: Collection[str]) -> list[str]:
        # At most len(history) ranked candidates can be removed as seen.
        limit = TOP_K + len(history)
        candidates = model.rank(limit, history=history)
        result = assemble(candidates, (), catalog=catalog, seen=history, k=TOP_K)
        if fallback is not None and len(result) < TOP_K:
            result = assemble(
                result,
                fallback.rank(limit, history=history),
                catalog=catalog,
                seen=history,
                k=TOP_K,
            )
        return result

    cold = recommend(())
    fields: dict[str, pa.DataType] = {
        "user_id": pa.string(),
        "parent_asin": pa.string(),
        "rank": pa.int16(),
    }
    schema = pa.schema(fields)
    with pq.ParquetWriter(fold / "top100.parquet", schema) as writer:
        for start in range(0, len(users), 512):
            user_col: list[str] = []
            item_col: list[str] = []
            ranks: list[int] = []
            for user in users.iloc[start : start + 512]:
                seen = histories.get(user)
                result = recommend(seen) if seen else cold
                user_col.extend([user] * len(result))
                item_col.extend(result)
                ranks.extend(range(1, len(result) + 1))
            writer.write_table(
                pa.Table.from_pydict(
                    {"user_id": user_col, "parent_asin": item_col, "rank": ranks},
                    schema=schema,
                )
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=Path)
    parser.add_argument("--model", choices=MODELS, default="TopPopular")
    args = parser.parse_args()
    model = MODELS[args.model].load(args.fold / "model.parquet")
    write_recommendations(args.fold, model)


if __name__ == "__main__":
    main()
