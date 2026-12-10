"""Run yearly ranking evaluation from CLI flags or a TOML experiment config."""

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import pandas as pd
from dotenv import load_dotenv

from recsys.data.folds import PAIR, candidate_catalog, yearly_fold
from recsys.data.load import read_reviews
from recsys.data.paths import dataset_uri
from recsys.evaluate import FoldMetrics, evaluate, pool_folds
from recsys.experiment_config import ExperimentConfig, load_config
from recsys.logging import get_logger, setup_logging
from recsys.model_selection import MODELS
from recsys.recommend import TOP_K
from recsys.training import FitAndSave, prepare_training

log = get_logger("yearly_eval")


def write_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _run_fold(
    reviews: pd.DataFrame,
    year: int,
    folder: Path,
    config: ExperimentConfig,
    fit_and_save: FitAndSave,
) -> tuple[FoldMetrics, dict[str, object]]:
    log.info("Preparing %d fold from %d loaded reviews", year, len(reviews))
    train, targets = yearly_fold(reviews, year, train_timestamps=True)
    if targets.empty:
        raise ValueError(f"No new test pairs for {config.category} in {year}")
    fold = folder / f"test_year={year}"
    fold.mkdir(exist_ok=False)
    log.info(
        "Fitting %s for %d: %d train pairs, %d targets",
        config.model,
        year,
        len(train),
        len(targets),
    )
    train[PAIR].to_parquet(fold / "train.parquet", index=False)
    targets.to_parquet(fold / "targets.parquet", index=False)
    catalog = candidate_catalog(train, targets)
    catalog.to_frame().to_parquet(fold / "catalog.parquet", index=False)
    hashes = {}
    for name in ("train.parquet", "targets.parquet", "catalog.parquet"):
        with (fold / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    details: dict[str, object] = {
        "test_year": year,
        "fold_files_sha256": hashes,
        "train_pairs": len(train),
        "test_pairs": len(targets),
    }
    targets[["user_id"]].drop_duplicates().to_parquet(
        fold / "queries.parquet", index=False
    )
    fit_and_save(train, catalog, year, fold / "model.parquet")
    del train, targets, catalog
    log.info("Reloading model and writing top-%d for %d", TOP_K, year)
    subprocess.run(
        [sys.executable, "-m", "recsys.recommend", str(fold), "--model", config.model],
        check=True,
    )
    log.info("Evaluating nDCG and coldness segments for %d", year)
    metrics = evaluate(fold)
    write_json(fold / "metrics.json", metrics)
    return metrics, details


def run_experiment(config: ExperimentConfig) -> Path:
    started = perf_counter()
    cols = ["user_id", "parent_asin", "timestamp"]
    last_year = max(config.years)
    log.info(
        "Reading %s reviews for %s through %d",
        "S3" if config.reviews is None else "local",
        config.category,
        last_year,
    )
    if config.reviews is None:
        load_dotenv(".env", override=False)
        reviews = read_reviews(
            config.category, columns=cols, years=range(1970, last_year + 1)
        )
        source = dataset_uri("reviews", config.category)
    else:
        reviews = pd.read_parquet(config.reviews, columns=cols)
        source = str(config.reviews.resolve())
    fit_and_save, model_config = prepare_training(config)
    run_id = uuid4().hex
    folder = config.runs_dir / run_id
    folder.mkdir(parents=True, exist_ok=False)
    write_json(
        folder / "config.json",
        {
            "category": config.category,
            "years": list(config.years),
            "model": model_config,
            "runs_dir": str(config.runs_dir.resolve()),
            "reviews": str(config.reviews.resolve()) if config.reviews else None,
        },
    )
    git = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    annual: dict[int, FoldMetrics] = {}
    folds = []
    for year in config.years:
        metrics, details = _run_fold(reviews, year, folder, config, fit_and_save)
        annual[year] = metrics
        folds.append(details)
    manifest: dict[str, object] = {
        "run_id": run_id,
        "git_sha": git.stdout.strip() or None,
        "category": config.category,
        "test_years": list(config.years),
        "source": source,
        "model": config.model,
        "k": TOP_K,
        "folds": folds,
    }
    if len(folds) == 1:
        manifest.update(folds[0])  # keep one-fold manifests readable by existing tools
    write_json(folder / "manifest.json", manifest)
    summary = pool_folds(list(annual.values()))
    write_json(
        folder / "metrics.json",
        {**summary, "by_year": annual} if len(annual) > 1 else summary,
    )
    write_json(folder / "timing.json", {"elapsed_seconds": perf_counter() - started})
    log.info("Finished %d fold(s) in %.1f s", len(annual), perf_counter() - started)
    print(f"{folder}: nDCG@50={summary['ndcg@50']}, nDCG@100={summary['ndcg@100']}")
    return folder


def run(
    year: int,
    category: str,
    root: Path,
    local: Path | None,
    *,
    model_name: str = "TopPopular",
) -> Path:
    return run_experiment(ExperimentConfig(category, (year,), model_name, root, local))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        help="TOML experiment config; explicit flags take precedence",
    )
    parser.add_argument("--category")
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument(
        "--year",
        type=int,
        action="append",
        help="Test year (repeat to select multiple years)",
    )
    parser.add_argument("--runs-dir", type=Path)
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
    try:
        base = (
            load_config(args.config) if args.config is not None else ExperimentConfig()
        )
        config = replace(
            base,
            category=args.category if args.category is not None else base.category,
            years=tuple(args.year) if args.year is not None else base.years,
            model=args.model if args.model is not None else base.model,
            logistic=base.logistic if args.model in (None, base.model) else None,
            runs_dir=args.runs_dir if args.runs_dir is not None else base.runs_dir,
            reviews=args.reviews if args.reviews is not None else base.reviews,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.verbose:
        setup_logging()
    folder = run_experiment(config)
    if args.mlflow:
        from recsys.tracking import publish_cli

        publish_cli(folder)


if __name__ == "__main__":
    main()
