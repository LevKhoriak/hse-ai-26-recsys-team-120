"""One expanding-window fold of first observed user/item pairs (UTC)."""

import pandas as pd

PAIR = ["user_id", "parent_asin"]
USER_BUCKETS = ["0", "1", "2+"]
ITEM_BUCKETS = ["0", "1", "2–4", "5–19", "20+"]


def yearly_fold(
    reviews: pd.DataFrame, year: int, *, train_timestamps: bool = False
) -> tuple[pd.DataFrame, pd.DataFrame]:
    start = pd.Timestamp(year, 1, 1, tz="UTC")
    end = pd.Timestamp(year + 1, 1, 1, tz="UTC")
    first = reviews.groupby(PAIR, sort=False, observed=True)["timestamp"].min()
    first = pd.to_datetime(first, utc=True)
    earlier = first[first < start]
    train = earlier.index.to_frame(index=False)
    if train_timestamps:
        train["timestamp"] = earlier.array
    targets = first[(first >= start) & (first < end)].index.to_frame(index=False)
    for key, col, bins, labels in [
        ("user_id", "user_bucket", [-1, 0, 1, float("inf")], USER_BUCKETS),
        ("parent_asin", "item_bucket", [-1, 0, 1, 4, 19, float("inf")], ITEM_BUCKETS),
    ]:
        counts = targets[key].map(train[key].value_counts()).fillna(0)
        targets[col] = pd.cut(counts, bins, labels=labels)
    return train, targets


def candidate_catalog(train: pd.DataFrame, targets: pd.DataFrame) -> pd.Series:
    """Retrospective catalog: items observed by the end of the test year."""
    return pd.concat(
        [train["parent_asin"], targets["parent_asin"]], ignore_index=True
    ).drop_duplicates()
