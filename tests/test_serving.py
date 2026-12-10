from collections.abc import Collection
from pathlib import Path

import pandas as pd

from recsys.recommend import write_recommendations
from recsys.serving import assemble


def test_assemble_filters_before_cutoff_and_backfills() -> None:
    assert assemble(
        ["seen", "missing", "B", "B"],
        ["B", "C", "D"],
        catalog={"seen", "B", "C", "D"},
        seen={"seen"},
        k=2,
    ) == ["B", "C"]


def test_fold_inference_accepts_another_ranker_without_test_targets(
    tmp_path: Path,
) -> None:
    class HistoryRanker:
        def rank(self, limit: int, *, history: Collection[str]) -> list[str]:
            candidates = ["old", "B"] if "old" in history else ["C", "B"]
            return candidates[:limit]

    pd.DataFrame({"user_id": ["warm", "cold"]}).to_parquet(tmp_path / "queries.parquet")
    pd.DataFrame({"user_id": ["warm"], "parent_asin": ["old"]}).to_parquet(
        tmp_path / "train.parquet"
    )
    pd.DataFrame({"parent_asin": ["old", "B", "C"]}).to_parquet(
        tmp_path / "catalog.parquet"
    )
    write_recommendations(tmp_path, HistoryRanker())
    rows = pd.read_parquet(tmp_path / "top100.parquet")
    assert list(rows.itertuples(index=False, name=None)) == [
        ("warm", "B", 1),
        ("cold", "C", 1),
        ("cold", "B", 2),
    ]
