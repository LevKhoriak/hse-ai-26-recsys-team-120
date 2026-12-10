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

from recsys.data.folds import candidate_catalog, yearly_fold
from recsys.data.load import read_reviews
from recsys.data.paths import dataset_uri
from recsys.evaluate import evaluate
from recsys.logging import get_logger, setup_logging
from recsys.model_selection import MODELS
from recsys.recommend import TOP_K

log = get_logger("yearly_eval")


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def run(
    year: int,
    category: str,
    root: Path,
    local: Path | None,
    *,
    model_name: str = "TopPopular",
) -> Path:
    model_type = MODELS[model_name]
    started = perf_counter()
    cols = ["user_id", "parent_asin", "timestamp"]
    log.info(
        "[1/5] Reading %s reviews for %s through %d",
        "S3" if local is None else "local",
        category,
        year,
    )
    if local is None:
        load_dotenv(".env", override=False)
        reviews = read_reviews(category, columns=cols, years=range(1970, year + 1))
        source = dataset_uri("reviews", category)
    else:
        reviews = pd.read_parquet(local, columns=cols)
        source = str(local.resolve())
    log.info("[2/5] Preparing %d fold from %d reviews", year, len(reviews))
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
    log.info(
        "[3/5] Saving fold and fitting %s: %d train pairs, %d targets → %s",
        model_name,
        len(train),
        len(targets),
        fold,
    )
    train.to_parquet(fold / "train.parquet", index=False)
    targets.to_parquet(fold / "targets.parquet", index=False)
    catalog = candidate_catalog(train, targets)
    catalog.to_frame().to_parquet(fold / "catalog.parquet", index=False)
    hashes = {}
    for name in ("train.parquet", "targets.parquet", "catalog.parquet"):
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
            "model": model_name,
            "k": TOP_K,
            "train_pairs": len(train),
            "test_pairs": len(targets),
        },
    )
    targets[["user_id"]].drop_duplicates().to_parquet(
        fold / "queries.parquet", index=False
    )
    model_type.fit(train, catalog).save(fold / "model.parquet")
    del train, targets, catalog
    log.info("[4/5] Reloading model and writing top-%d recommendations", TOP_K)
    subprocess.run(
        [sys.executable, "-m", "recsys.recommend", str(fold), "--model", model_name],
        check=True,
    )
    log.info("[5/5] Evaluating nDCG@50, nDCG@100 and coldness segments")
    metrics = evaluate(fold)
    write_json(folder / "metrics.json", metrics)
    write_json(folder / "timing.json", {"elapsed_seconds": perf_counter() - started})
    log.info("Finished in %.1f s", perf_counter() - started)
    print(f"{folder}: nDCG@50={metrics['ndcg@50']}, nDCG@100={metrics['ndcg@100']}")
    return folder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--category", default="Amazon_Fashion")
    parser.add_argument("--model", choices=MODELS, default="TopPopular")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--runs-dir", type=Path, default=Path("data/runs"))
    parser.add_argument(
        "--reviews", type=Path, help="Local cleaned review Parquet instead of S3"
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Log pipeline stages and elapsed time",
    )
    parser.add_argument(
        "--mlflow",
        action="store_true",
        help="Publish summary to the shared tracking server",
    )
    args = parser.parse_args()
    if args.verbose:
        setup_logging()
    folder = run(
        args.year, args.category, args.runs_dir, args.reviews, model_name=args.model
    )
    if args.mlflow:
        from recsys.tracking import publish_cli

        publish_cli(folder)


if __name__ == "__main__":
    main()
