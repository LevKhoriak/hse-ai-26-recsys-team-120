"""Pointwise logistic ranker on snapshot popularity and title cosine similarity."""

from __future__ import annotations

import json
from collections.abc import Collection
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from recsys.data.folds import PAIR

NEGATIVES_PER_POSITIVE = 4
SEED = 42


def _sample_negatives(
    users: npt.NDArray[np.int64],
    observed: npt.NDArray[np.int64],
    available: npt.NDArray[np.int64],
    n_items: int,
) -> npt.NDArray[np.int64]:
    """Uniform draws with replacement, excluding all known positives in train."""
    rng = np.random.default_rng(SEED)
    offsets = np.repeat(users, NEGATIVES_PER_POSITIVE) * n_items
    result = rng.choice(available, size=len(offsets))
    pending = np.arange(len(offsets))
    for _ in range(16):
        keys = offsets[pending] + result[pending]
        locations = np.searchsorted(observed, keys).clip(max=len(observed) - 1)
        pending = pending[observed[locations] == keys]
        if not len(pending):
            return result
        result[pending] = rng.choice(available, size=len(pending))
    # Near-saturated users might rarely accept a random draw.
    for offset in np.unique(offsets[pending]):
        start, stop = np.searchsorted(observed, [offset, offset + n_items])
        unseen = np.setdiff1d(
            available, observed[start:stop] - offset, assume_unique=True
        )
        slots = pending[offsets[pending] == offset]
        result[slots] = rng.choice(unseen, size=len(slots))
    return result


def _training_features(
    train: pd.DataFrame,
    items: pd.Index[str],
    vectors: csr_matrix,
    cutoff: pd.Timestamp,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int64]]:
    from sklearn.preprocessing import normalize

    train = train.sort_values(PAIR)
    users = pd.factorize(train["user_id"])[0]
    reviewed = items.get_indexer(pd.Index(train["parent_asin"]))
    snapshot = (train["timestamp"] < cutoff).to_numpy()
    counts = np.bincount(reviewed[snapshot], minlength=len(items))
    # Mirror the retrospective evaluation catalog at the end of the label year.
    # Otherwise zero snapshot popularity is possible only for positives.
    available = np.unique(reviewed)
    seen_count = np.bincount(users)
    supervised = ~snapshot & (seen_count[users] < len(available))
    label_users = users[supervised]
    positive = reviewed[supervised]
    if not len(positive):
        raise ValueError(
            "LogisticRanker needs training positives and eligible negatives"
        )
    observed = np.sort(users * len(items) + reviewed)
    negative = _sample_negatives(label_users, observed, available, len(items))
    candidates = np.concatenate((positive, negative))
    query_users = np.concatenate(
        (label_users, np.repeat(label_users, NEGATIVES_PER_POSITIVE))
    )
    labels = np.zeros(len(candidates), dtype=np.int64)
    labels[: len(positive)] = 1
    history = csr_matrix(
        (
            np.ones(snapshot.sum(), dtype=np.float32),
            (users[snapshot], reviewed[snapshot]),
        ),
        shape=(users.max() + 1, len(items)),
    )
    profiles = normalize(history @ vectors, copy=False) if vectors.shape[1] else None
    features = np.zeros((len(candidates), 2))
    features[:, 0] = np.log1p(counts[candidates])
    if profiles is not None:
        for start in range(0, len(candidates), 65536):
            batch = slice(start, start + 65536)
            common = profiles[query_users[batch]].multiply(vectors[candidates[batch]])
            features[batch, 1] = np.asarray(common.sum(axis=1)).ravel()
    return features, labels


class LogisticRanker:
    def __init__(
        self,
        items: list[str],
        popularity: npt.NDArray[np.int64],
        titles: csr_matrix,
        weights: tuple[float, float],
    ) -> None:
        self._items = items  # sorted by ID; row index is also the tie-break key
        self._item_index = {item: i for i, item in enumerate(items)}
        self._popularity = popularity
        self._titles = titles
        self._terms = titles.T.tocsr()
        self.weights = weights
        self._base_scores = weights[0] * np.log1p(popularity)
        self._base_order = np.lexsort((np.arange(len(items)), -self._base_scores))
        self._base_position = np.empty_like(self._base_order)
        self._base_position[self._base_order] = np.arange(len(items))

    @classmethod
    def fit(
        cls,
        train: pd.DataFrame,
        catalog: pd.Series,
        *,
        label_year: int,
        titles: pd.Series | None,
        c: float = 1.0,
    ) -> LogisticRanker:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression

        cutoff = pd.Timestamp(label_year, 1, 1, tz="UTC")
        snapshot = train.loc[train["timestamp"] < cutoff, "parent_asin"].unique()
        if not len(snapshot):
            raise ValueError("LogisticRanker needs interactions before its label year")
        items: pd.Index[str] = pd.Index(sorted(catalog.unique()))
        vectors = csr_matrix((len(items), 0), dtype=np.float32)
        if titles is not None:
            encoder = TfidfVectorizer(dtype=np.float32, min_df=2, max_df=0.25)
            documents = titles.reindex(items).fillna("")
            try:
                encoder.fit(documents.loc[snapshot])
            except ValueError as exc:
                if not any(
                    msg in str(exc)
                    for msg in (
                        "empty vocabulary",
                        "no terms remain",
                        "max_df corresponds",
                    )
                ):
                    raise
                raise ValueError(
                    "No usable title vocabulary in the training snapshot"
                ) from exc
            vectors = csr_matrix(encoder.transform(documents))
        features, labels = _training_features(train, items, vectors, cutoff)
        estimator = LogisticRegression(C=c).fit(features, labels)
        counts = train["parent_asin"].value_counts().reindex(items, fill_value=0)
        popularity, title = map(float, estimator.coef_[0])
        return cls(
            items.tolist(),
            np.asarray(counts, dtype=np.int64),
            vectors,
            (popularity, title),
        )

    def save(self, path: Path) -> None:
        matrix = self._titles
        offsets = pa.array(matrix.indptr, type=pa.int32())
        table = pa.table(
            {
                "parent_asin": pa.array(self._items, type=pa.string()),
                "popularity": pa.array(self._popularity),
                "terms": pa.ListArray.from_arrays(offsets, pa.array(matrix.indices)),
                "tfidf": pa.ListArray.from_arrays(offsets, pa.array(matrix.data)),
            }
        ).replace_schema_metadata(
            {"weights": json.dumps(self.weights), "n_terms": str(matrix.shape[1])}
        )
        pq.write_table(table, path)

    @classmethod
    def load(cls, path: str | Path) -> LogisticRanker:
        table = pq.read_table(path).combine_chunks()
        metadata = table.schema.metadata
        popularity, title = json.loads(metadata[b"weights"])
        terms = table["terms"].chunk(0)
        tfidf = table["tfidf"].chunk(0)
        assert isinstance(terms, pa.ListArray) and isinstance(tfidf, pa.ListArray)
        vectors = csr_matrix(
            (
                tfidf.values.to_numpy(),
                terms.values.to_numpy(),
                terms.offsets.to_numpy(),
            ),
            shape=(len(table), int(metadata[b"n_terms"])),
        )
        return cls(
            pd.Index(table["parent_asin"].to_pandas(), dtype="str").tolist(),
            table["popularity"].to_numpy(),
            vectors,
            (popularity, title),
        )

    def rank(self, limit: int, *, history: Collection[str] = ()) -> list[str]:
        """Rank the full catalog, scoring only nonzero title overlaps explicitly."""
        if limit < 0:
            raise ValueError("limit must be non-negative")
        if not limit:
            return []
        history_rows = sorted(
            {self._item_index[item] for item in history if item in self._item_index}
        )
        if not history_rows or not self.weights[1] or not self._titles.shape[1]:
            return [self._items[i] for i in self._base_order[:limit]]
        profile = (
            csr_matrix(np.ones((1, len(history_rows)), dtype=np.float32))
            @ self._titles[history_rows]
        )
        if not profile.nnz:
            return [self._items[i] for i in self._base_order[:limit]]
        profile.data /= np.linalg.norm(profile.data)
        overlaps = profile @ self._terms
        touched = overlaps.indices
        # An untouched candidate keeps its base score. If overlaps can only
        # improve scores, no untouched item outside the base top-k can enter.
        # Otherwise, scan enough of the base order to get k untouched items.
        prefix = min(
            len(self._items), limit if self.weights[1] > 0 else limit + len(touched)
        )
        positions = self._base_position[touched]
        keep = np.ones(prefix, dtype=np.bool_)
        keep[positions[positions < prefix]] = False
        untouched = self._base_order[:prefix][keep][:limit]
        candidates = np.concatenate((touched, untouched))
        scores = self._base_scores[candidates]
        scores[: len(touched)] += self.weights[1] * overlaps.data
        if len(scores) > limit:
            threshold = np.partition(scores, len(scores) - limit)[len(scores) - limit]
            better = np.flatnonzero(scores > threshold)
            tied = np.flatnonzero(scores == threshold)
            needed = limit - len(better)
            if len(tied) > needed:
                tied = tied[np.argpartition(candidates[tied], needed - 1)[:needed]]
            take = np.concatenate((better, tied))
            candidates, scores = candidates[take], scores[take]
        return [self._items[i] for i in candidates[np.lexsort((candidates, -scores))]]
