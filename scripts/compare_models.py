"""Compares baseline model families on the same chronological split and metrics.

Usage:
    python scripts/compare_models.py <repo_path> <owner> <repo_name>

Requires GITHUB_TOKEN to be set in a .env file at the project root (see
.env.example) or in the environment.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from codeforecast.models import (
    build_training_dataset,
    chronological_train_test_split,
    evaluate_model,
    train_gradient_boosting_baseline,
    train_logistic_regression_baseline,
    train_random_forest_baseline,
)

MODELS = {
    "logistic_regression": train_logistic_regression_baseline,
    "random_forest": train_random_forest_baseline,
    "gradient_boosting": train_gradient_boosting_baseline,
}


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: python scripts/compare_models.py <repo_path> <owner> <repo_name>")
        raise SystemExit(1)

    repo_path, owner, repo_name = sys.argv[1], sys.argv[2], sys.argv[3]

    load_dotenv()
    token = os.environ["GITHUB_TOKEN"]

    frame = build_training_dataset(repo_path, owner, repo_name, token)
    train_frame, test_frame = chronological_train_test_split(frame)

    print(f"train rows: {len(train_frame)} (positive: {train_frame['label'].sum()})")
    print(f"test rows: {len(test_frame)} (positive: {test_frame['label'].sum()})")
    print()
    header = f"{'model':<20} {'precision':>9} {'recall':>9} {'f1':>9} {'roc_auc':>9} {'pr_auc':>9}"
    print(header)

    for name, train_fn in MODELS.items():
        model = train_fn(train_frame)
        result = evaluate_model(model, test_frame)
        print(
            f"{name:<20} {result.precision:>9.3f} {result.recall:>9.3f} "
            f"{result.f1:>9.3f} {result.roc_auc:>9.3f} {result.pr_auc:>9.3f}"
        )


if __name__ == "__main__":
    main()
