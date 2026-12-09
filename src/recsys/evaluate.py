"""Evaluate persisted top-100 lists against binary yearly targets."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from recsys.data.folds import ITEM_BUCKETS, PAIR, USER_BUCKETS


def evaluate(fold: Path) -> dict[str, object]:
    targets = pd.read_parquet(fold / "targets.parquet").set_index(PAIR)
    # Keep one rank per target, not 100 rows per test user in memory.
    ranks = np.full(len(targets), np.inf)
    for batch in pq.ParquetFile(fold / "top100.parquet").iter_batches():
        rows = batch.to_pandas()
        index = targets.index.get_indexer(pd.MultiIndex.from_frame(rows[PAIR]))
        hits = index >= 0
        ranks[index[hits]] = rows["rank"].to_numpy()[hits]
    targets = targets.reset_index()
    discounts = 1 / np.log2(np.arange(1, 101) + 1)
    ideal = np.r_[0, discounts.cumsum()]

    def macro(group: pd.DataFrame, k: int) -> float | None:
        if group.empty:
            return None
        sums = group.groupby("user_id")[f"dcg{k}"].agg(["sum", "size"])
        return float((sums["sum"] / ideal[sums["size"].clip(upper=k)]).mean())

    for k in (50, 100):
        targets[f"dcg{k}"] = np.where(ranks <= k, 1 / np.log2(ranks + 1), 0)
    segments = []
    groups = targets.groupby(["user_bucket", "item_bucket"], observed=True)
    for user in USER_BUCKETS:
        for item in ITEM_BUCKETS:
            group = (
                groups.get_group((user, item))
                if (user, item) in groups.indices
                else targets.iloc[:0]
            )
            segments.append(
                {
                    "user_bucket": user,
                    "item_bucket": item,
                    "users": group.user_id.nunique(),
                    "targets": len(group),
                    "ndcg@50": macro(group, 50),
                }
            )
    return {
        "users": targets.user_id.nunique(),
        "targets": len(targets),
        "ndcg@50": macro(targets, 50),
        "ndcg@100": macro(targets, 100),
        "segments": segments,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fold", type=Path)
    print(json.dumps(evaluate(parser.parse_args().fold), indent=2, ensure_ascii=False))
