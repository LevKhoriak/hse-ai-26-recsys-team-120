"""Publish an existing yearly_eval run; local artifacts remain authoritative."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID

from dotenv import load_dotenv

EXPERIMENT = "yearly-eval"


def publish(folder: Path) -> str:
    load_dotenv(".env", override=False)
    uri = os.environ.get("MLFLOW_TRACKING_URI", "")
    url = urlsplit(uri)
    if (
        url.username
        or url.password
        or not url.hostname
        or not (
            url.scheme == "https"
            or (
                url.scheme == "http"
                and url.hostname in {"localhost", "127.0.0.1", "::1"}
            )
        )
    ):
        raise ValueError("Set MLFLOW_TRACKING_URI to HTTPS or a local SSH tunnel")
    try:
        import mlflow
    except ImportError as exc:
        raise RuntimeError(
            "Install tracking support: uv sync --extra tracking"
        ) from exc

    def read(name: str) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads((folder / name).read_text()))

    manifest = read("manifest.json")
    metrics = read("metrics.json")
    timing = read("timing.json")
    local_id = UUID(manifest["run_id"]).hex
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(EXPERIMENT)
    client = mlflow.MlflowClient(tracking_uri=uri)
    existing = client.search_runs(
        [exp.experiment_id],
        filter_string=(
            f"tags.local_run_id = '{local_id}' AND attributes.status = 'FINISHED'"
        ),
        max_results=1,
    )
    if existing:
        run_id = existing[0].info.run_id
    else:
        with mlflow.start_run(
            experiment_id=exp.experiment_id,
            run_name=" / ".join(
                str(manifest[k]) for k in ("model", "category", "test_year")
            ),
            tags={
                "local_run_id": local_id,
                "git_sha": manifest.get("git_sha") or "unknown",
            },
        ) as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {k: manifest[k] for k in ("category", "test_year", "model", "k")}
            )
            mlflow.log_metrics(
                {
                    "ndcg_at_50": metrics["ndcg@50"],
                    "ndcg_at_100": metrics["ndcg@100"],
                    "users": metrics["users"],
                    "targets": metrics["targets"],
                    "elapsed_seconds": timing["elapsed_seconds"],
                },
                synchronous=True,
            )
            # Explicit allowlist: never upload per-user history or predictions.
            for name in ("manifest.json", "metrics.json", "timing.json"):
                mlflow.log_artifact(str(folder / name))
    (folder / "mlflow.json").write_text(
        json.dumps(
            {
                "experiment_id": exp.experiment_id,
                "run_id": run_id,
            },
            indent=2,
        )
        + "\n"
    )
    return str(run_id)


def publish_cli(folder: Path) -> None:
    try:
        run_id = publish(folder)
    except Exception as exc:
        raise SystemExit(
            f"MLflow upload failed ({exc}). Local results: {folder}"
        ) from exc
    print(f"MLflow run: {run_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    publish_cli(parser.parse_args().folder)
