"""Publish an existing yearly_eval run; local artifacts remain authoritative."""

import argparse
import json
import os
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlsplit
from uuid import UUID

from dotenv import load_dotenv

from recsys.model_export import EXPORTS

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
    export = EXPORTS.get(manifest["model"])
    years = manifest.get("test_years") or [manifest["test_year"]]
    models = (
        {
            int(year): folder / f"test_year={int(year)}" / "model.parquet"
            for year in years
        }
        if export is not None
        else {}
    )
    for model_path in models.values():
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing model artifact: {model_path}")
    year_labels = ",".join(map(str, years))

    def model_tag(year: int) -> str:
        return "ranking_model_uri" if len(years) == 1 else f"ranking_model_uri.{year}"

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

    def publish_models(run_id: str, selected_years: list[int]) -> None:
        if export is None or not selected_years:
            return
        with export.bundle() as code:
            for year in selected_years:
                name = manifest["model"]
                if len(years) > 1:
                    name = f"{name}-{year}"
                info = mlflow.pyfunc.log_model(
                    name=name,
                    loader_module=export.loader_module,
                    code_paths=[str(code)],
                    data_path=str(models[year]),
                    pip_requirements=export.pinned_requirements(),
                )
                client.set_tag(run_id, model_tag(year), info.model_uri)

    if existing:
        run_id = existing[0].info.run_id
        missing = [
            year for year in models if not existing[0].data.tags.get(model_tag(year))
        ]
        if missing:
            with mlflow.start_run(run_id=run_id):
                publish_models(run_id, missing)
    else:
        with mlflow.start_run(
            experiment_id=exp.experiment_id,
            run_name=f"{manifest['model']} / {manifest['category']} / {year_labels}",
            tags={
                "local_run_id": local_id,
                "git_sha": manifest.get("git_sha") or "unknown",
                "training_entrypoint": "recsys.yearly_eval",
            },
        ) as run:
            run_id = run.info.run_id
            params = {k: manifest[k] for k in ("category", "model", "k")}
            if len(years) == 1:
                params["test_year"] = years[0]
            else:
                params["test_years"] = year_labels
            mlflow.log_params(params)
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
            for name in ("manifest.json", "metrics.json", "timing.json", "config.json"):
                if (folder / name).is_file():
                    mlflow.log_artifact(str(folder / name))
            publish_models(run_id, list(models))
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
