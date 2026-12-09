"""TopPopular: fit on distinct train pairs, persist order, infer in batches."""

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

TOP_K = 100


def fit(train: pd.DataFrame, catalog: pd.Series) -> pd.DataFrame:
    counts = train.groupby("parent_asin")["user_id"].nunique()
    model = catalog.drop_duplicates().rename("parent_asin").to_frame()
    model["popularity"] = model["parent_asin"].map(counts).fillna(0).astype("int64")
    return model.sort_values(["popularity", "parent_asin"], ascending=[False, True])


def recommend(fold: Path) -> None:
    """Only load inference inputs: model, seen pairs and query user IDs."""
    items = pd.read_parquet(fold / "model.parquet")["parent_asin"].tolist()
    users = pd.read_parquet(fold / "queries.parquet")["user_id"]
    train = pd.read_parquet(fold / "train.parquet")
    histories = (
        train.loc[train.user_id.isin(users)].groupby("user_id")["parent_asin"].agg(set)
    ).to_dict()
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
                if seen:
                    # At most len(seen) candidates can be removed from this prefix.
                    result = [x for x in items[: TOP_K + len(seen)] if x not in seen]
                    result = result[:TOP_K]
                else:
                    result = items[:TOP_K]
                user_col.extend([user] * len(result))
                item_col.extend(result)
                ranks.extend(range(1, len(result) + 1))
            writer.write_table(
                pa.Table.from_pydict(
                    {"user_id": user_col, "parent_asin": item_col, "rank": ranks},
                    schema=schema,
                )
            )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Reload TopPopular and rank one fold")
    parser.add_argument("fold", type=Path)
    recommend(parser.parse_args().fold)
