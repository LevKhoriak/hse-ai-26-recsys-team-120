"""End-to-end oracle: actual prepare/save/subprocess reload/rank/evaluate."""

import json
from math import log2
from pathlib import Path

import pandas as pd
import pytest

from recsys.data.folds import PAIR
from recsys.evaluate import evaluate
from recsys.yearly_eval import run


def test_yearly_smoke(tmp_path: Path) -> None:
    rows = [
        ("u", "A", "2019-01-01"),
        ("v", "A", "2021-12-31"),
        ("v", "B", "2021-12-31"),
        ("u", "A", "2022-01-01"),  # already reviewed
        ("u", "B", "2022-01-01"),
        ("u", "C", "2022-12-31"),
        ("u", "C", "2022-12-02"),  # only one target
        ("new", "C", "2022-03-01"),
        ("future", "D", "2023-01-01"),
    ]
    local = tmp_path / "reviews.parquet"
    pd.DataFrame(rows, columns=[*PAIR, "timestamp"]).to_parquet(local, index=False)
    folder = run(2022, "Amazon_Fashion", tmp_path / "runs", local)
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["run_id"] == folder.name
    assert manifest["train_pairs"] == manifest["test_pairs"] == 3
    fold = folder / "test_year=2022"
    recs = pd.read_parquet(fold / "top100.parquet")
    assert recs[recs.user_id == "u"].parent_asin.tolist() == ["B", "C"]
    assert recs[recs.user_id == "new"].parent_asin.tolist() == ["A", "B", "C"]
    metrics = json.loads((folder / "metrics.json").read_text())
    assert metrics == evaluate(fold)  # metrics-only rerun
    assert metrics["ndcg@50"] == metrics["ndcg@100"] == 0.75
    cells = {(s["user_bucket"], s["item_bucket"]): s for s in metrics["segments"]}
    assert cells["0", "0"]["ndcg@50"] == 0.5
    assert cells["1", "0"]["ndcg@50"] == pytest.approx(1 / log2(3))
    assert cells["1", "1"]["ndcg@50"] == 1
    assert cells["2+", "20+"]["ndcg@50"] is None


def test_cutoffs_and_misses(tmp_path: Path) -> None:
    # Four equal-weight users, with targets at 50, 51, 100, and outside top-100.
    rows = [("old", f"P{i:03}", "2021-12-31") for i in range(101)]
    rows += [(str(i), f"P{i:03}", "2022-01-01") for i in (49, 50, 99, 100)]
    local = tmp_path / "reviews.parquet"
    pd.DataFrame(rows, columns=[*PAIR, "timestamp"]).to_parquet(local, index=False)
    folder = run(2022, "Amazon_Fashion", tmp_path / "runs", local)
    m = json.loads((folder / "metrics.json").read_text())
    assert m["users"] == 4
    assert m["ndcg@50"] == pytest.approx(1 / log2(51) / 4)
    assert m["ndcg@100"] == pytest.approx(sum(1 / log2(i) for i in (51, 52, 101)) / 4)
