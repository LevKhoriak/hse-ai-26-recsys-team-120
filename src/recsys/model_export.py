"""Describe which model state and code can be published as an MLflow pyfunc."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory


@dataclass(frozen=True)
class ModelExport:
    loader_module: str
    files: tuple[str, ...]
    requirements: tuple[str, ...]

    @contextmanager
    def bundle(self) -> Iterator[Path]:
        source = Path(__file__).with_name("models")
        with TemporaryDirectory() as temp:
            package = Path(temp) / "recsys_model_bundle"
            package.mkdir()
            (package / "__init__.py").touch()
            for name in self.files:
                copyfile(source / name, package / name)
            yield package

    def pinned_requirements(self) -> list[str]:
        return [f"{lib}=={version(lib)}" for lib in self.requirements]


# Explicit opt-in: never publish arbitrary model state from a run folder.
EXPORTS = {
    "TopPopular": ModelExport(
        loader_module="recsys_model_bundle.top_popular_pyfunc",
        files=("top_popular.py", "top_popular_pyfunc.py"),
        requirements=("pandas", "pyarrow", "mlflow-skinny"),
    ),
}
