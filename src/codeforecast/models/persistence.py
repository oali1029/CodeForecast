"""Saves and loads a trained model together with the metadata needed to use it.

A fitted estimator alone is not enough to make a prediction match what was
measured during evaluation: the classification threshold and the exact
feature columns (and their order) must travel with it. ModelBundle keeps
those together so a persisted model cannot silently be used with the wrong
threshold or feature set.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib

_MODEL_FILENAME = "model.joblib"
_METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class ModelBundle:
    model: Any
    threshold: float
    feature_columns: list[str]
    model_type: str
    trained_at: str
    source_repo: str


def save_model_bundle(bundle: ModelBundle, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)

    joblib.dump(bundle.model, directory / _MODEL_FILENAME)

    metadata = asdict(bundle)
    del metadata["model"]
    (directory / _METADATA_FILENAME).write_text(json.dumps(metadata, indent=2))


def load_model_bundle(directory: str | Path) -> ModelBundle:
    directory = Path(directory)

    model = joblib.load(directory / _MODEL_FILENAME)
    metadata = json.loads((directory / _METADATA_FILENAME).read_text())

    return ModelBundle(model=model, **metadata)
