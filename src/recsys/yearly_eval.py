"""Local, single-fold TopPopular experiment. See README for the command."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv

from recsys.data.folds import yearly_fold
from recsys.data.load import read_reviews
from recsys.data.paths import dataset_uri
from recsys.evaluate import evaluate
from recsys.top_popular import fit


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run(year: int, category: str, root: Path, local: Path | None) -> Path:
    started = perf_counter()
    cols = ["user_id", "parent_asin", "timestamp"]
    if local is None:
        load_dotenv(".env", override=False)
        reviews = read_reviews(category, columns=cols, years=range(1970, year + 1))
        source = dataset_uri("reviews", category)
    else:
        reviews = pd.read_parquet(local, columns=cols)
        source = str(local.resolve())
    train, targets = yearly_fold(reviews, year)
    del reviews
    if targets.empty:
        raise ValueError(f"No new test pairs for {category} in {year}")
    run_id = uuid4().hex
    folder = root / run_id
    fold = folder / f"test_year={year}"
    fold.mkdir(parents=True, exist_ok=False)
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    train.to_parquet(fold / "train.parquet", index=False)
    targets.to_parquet(fold / "targets.parquet", index=False)
    hashes = {}
    for name in ("train.parquet", "targets.parquet"):
        with (fold / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    write_json(
        folder / "manifest.json",
        {
            "run_id": run_id,
            "git_sha": git.stdout.strip() or None,
            "category": category,
            "test_year": year,
            "source": source,
            "fold_files_sha256": hashes,
            "model": "TopPopular",
            "k": 100,
            "train_pairs": len(train),
            "test_pairs": len(targets),
        },
    )
    targets[["user_id"]].drop_duplicates().to_parquet(
        fold / "queries.parquet", index=False
    )
    catalog = pd.concat([train.parent_asin, targets.parent_asin], ignore_index=True)
    fit(train, catalog).to_parquet(fold / "model.parquet", index=False)
    del train, targets, catalog
    subprocess.run([sys.executable, "-m", "recsys.top_popular", str(fold)], check=True)
    metrics = evaluate(fold)
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "timing.json", {"elapsed_seconds": perf_counter() - started})
    print(f"{folder}: nDCG@50={metrics['ndcg@50']}, nDCG@100={metrics['ndcg@100']}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="Amazon_Fashion")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument(
        "--reviews", type=Path, help="Local cleaned review Parquet instead of S3"
    )
    args = parser.parse_args()
    run(args.year, args.category, args.runs_dir, args.reviews)


if __name__ == "__main__":
    main()
