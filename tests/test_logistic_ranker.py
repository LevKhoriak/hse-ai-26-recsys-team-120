import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from recsys.data.folds import PAIR, yearly_fold
from recsys.experiment_config import load_config
from recsys.models.logistic_ranker import LogisticRanker, _training_features
from recsys.yearly_eval import run_experiment


def test_training_features_use_snapshot_and_sample_unobserved_pairs() -> None:
    reviews = pd.DataFrame(
        [
            ("u", "A", "2019-01-01"),
            ("old", "B", "2019-01-01"),
            ("old", "C", "2019-01-01"),
            ("u", "A", "2020-01-01"),  # not a new positive
            ("u", "B", "2020-01-01"),
            ("u", "D", "2020-01-01"),
            ("v", "E", "2020-01-01"),
            ("u", "C", "2021-01-01"),  # test pair is not read by the sampler
            ("u", "F", "2021-01-01"),  # test-only item cannot be a training negative
        ],
        columns=[*PAIR, "timestamp"],
    )
    train, _ = yearly_fold(reviews, 2021, train_timestamps=True)
    items = pd.Index(list("ABCDEF"))
    vectors = csr_matrix(
        [[1, 0], [0, 1], [0, 1], [1, 0], [1, 0], [0, 1]], dtype=np.float32
    )
    x, y = _training_features(
        train, items, vectors, pd.Timestamp("2020-01-01", tz="UTC")
    )
    assert y.tolist() == [1, 1, 1, *([0] * 12)]
    # B's own review by u cannot boost its popularity or similarity to u's history.
    # D is cold but similar to A. The cold user v has no profile at all.
    np.testing.assert_allclose(x[:3], [[np.log(2), 0], [0, 1], [0, 0]])
    # C and E are eligible for u, including the cold E but not test-only F.
    assert {tuple(row) for row in x[3:11]} == {(np.log(2), 0), (0, 1)}


@pytest.mark.parametrize("title_weight", [2.0, -2.0])
def test_sparse_rank_matches_full_scoring_and_survives_reload(
    tmp_path: Path, title_weight: float
) -> None:
    items = list("ABCDEFG")
    counts = np.array([4, 12, 0, 0, 3, 0, 0], dtype=np.int64)
    vectors = np.array([[1, 0], [0, 1], [1, 0], [1, 0], [0, 1], [0, 0], [1, 0]])
    ranker = LogisticRanker(
        items, counts, csr_matrix(vectors, dtype=np.float32), (0.25, title_weight)
    )
    path = tmp_path / "model.parquet"
    ranker.save(path)
    restored = LogisticRanker.load(path)
    assert restored.weights == ranker.weights
    for history in [[], ["A"], ["A", "B", "unknown"], ["F"]]:
        total = sum(
            (vectors[items.index(i)] for i in set(history) & set(items)), np.zeros(2)
        )
        profile = total / (np.linalg.norm(total) or 1)
        score = 0.25 * np.log1p(counts) + title_weight * (vectors @ profile)
        expected = [items[i] for i in np.lexsort((np.arange(len(items)), -score))]
        for k in range(len(items) + 2):
            assert (
                ranker.rank(k, history=history)
                == restored.rank(k, history=history)
                == expected[:k]
            )
    if title_weight > 0:
        assert restored.rank(2, history=["A"]) == ["A", "C"]


def test_logistic_yearly_evaluation_uses_local_titles(tmp_path: Path) -> None:
    items = [f"item{i}" for i in range(12)]
    rows = [(f"user{i}", item, "2020-01-01") for i, item in enumerate(items)]
    rows.extend([("user0", items[1], "2021-01-01"), ("user0", "new", "2022-01-01")])
    reviews = tmp_path / "reviews.parquet"
    pd.DataFrame(rows, columns=[*PAIR, "timestamp"]).to_parquet(reviews, index=False)
    titles = tmp_path / "titles.parquet"
    pd.DataFrame(
        {
            "parent_asin": [*items, "new"],
            "title": [
                "sneakers",
                "sneakers",
                *[f"word{i}" for i in range(10)],
                "sneakers",
            ],
        }
    ).to_parquet(titles, index=False)
    config = tmp_path / "config.toml"
    config.write_text(
        f'reviews = "{reviews}"\nruns_dir = "{tmp_path / "runs"}"\n'
        '[model]\nname = "LogisticRanker"\nfeatures = "title"\n'
        f'c = 0.5\ntitles = "{titles}"\n'
    )
    folder = run_experiment(load_config(config))
    effective = json.loads((folder / "config.json").read_text())
    assert effective["model"] == {
        "name": "LogisticRanker",
        "features": "title",
        "titles": str(titles),
        "c": 0.5,
    }
    fold = folder / "test_year=2022"
    recs = pd.read_parquet(fold / "top100.parquet")
    assert set(recs.parent_asin) == {"new", *items[2:]}
    assert json.loads((fold / "metrics.json").read_text())["ndcg@50"] > 0


@pytest.mark.parametrize(
    "option", ["c = 0", "c = true", "c = inf", 'features = "image"', 'tiles = "x"']
)
def test_invalid_logistic_options_rejected(tmp_path: Path, option: str) -> None:
    config = tmp_path / "bad.toml"
    config.write_text(f'[model]\nname = "LogisticRanker"\n{option}\n')
    with pytest.raises(ValueError):
        load_config(config)
