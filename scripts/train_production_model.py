"""Trains and persists the model used for single-commit risk prediction.

Usage:
    python scripts/train_production_model.py <repo_path> <owner> <repo_name>

Unlike the evaluation scripts, this trains on the full labeled dataset
rather than holding out a test set: the goal here is the best deployable
model, not an unbiased performance estimate (that estimate already exists
in docs/evaluation.md). The threshold is still selected on a held-out
validation split, never on data the model was fit on.

Logistic regression is used because it is the best documented result for
the current (history-aware) feature set - see the "Feature Expansion"
section of docs/evaluation.md. The persisted model is written to ./models,
which is gitignored: it is a derived artifact, regenerated from a live,
changing repository, not something to commit.

Requires GITHUB_TOKEN to be set in a .env file at the project root (see
.env.example) or in the environment.
"""

from __future__ import annotations

import os
import sys
from datetime import UTC, datetime

from dotenv import load_dotenv

from codeforecast.models import (
    ModelBundle,
    build_training_dataset,
    chronological_train_test_split,
    save_model_bundle,
    select_best_f1_threshold,
    train_logistic_regression_baseline,
)
from codeforecast.models.train import FEATURE_COLUMNS

MODEL_DIRECTORY = "models"


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: python scripts/train_production_model.py <repo_path> <owner> <repo_name>")
        raise SystemExit(1)

    repo_path, owner, repo_name = sys.argv[1], sys.argv[2], sys.argv[3]

    load_dotenv()
    token = os.environ["GITHUB_TOKEN"]

    frame = build_training_dataset(repo_path, owner, repo_name, token)
    sub_train_frame, validation_frame = chronological_train_test_split(frame, test_size=0.2)

    validation_model = train_logistic_regression_baseline(sub_train_frame)
    threshold = select_best_f1_threshold(validation_model, validation_frame)

    final_model = train_logistic_regression_baseline(frame)

    bundle = ModelBundle(
        model=final_model,
        threshold=threshold,
        feature_columns=FEATURE_COLUMNS,
        model_type="logistic_regression",
        trained_at=datetime.now(UTC).isoformat(),
        source_repo=f"{owner}/{repo_name}",
    )
    save_model_bundle(bundle, MODEL_DIRECTORY)

    print(f"trained on {len(frame)} rows ({frame['label'].sum()} positive)")
    print(f"selected threshold: {threshold:.3f}")
    print(f"saved to {MODEL_DIRECTORY}/")


if __name__ == "__main__":
    main()
