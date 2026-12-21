"""Reproduces the logistic regression baseline training run against a real repository.

Usage:
    python scripts/train_baseline.py <repo_path> <owner> <repo_name>

Example:
    python scripts/train_baseline.py /path/to/local/scrapy-clone scrapy scrapy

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
    train_logistic_regression_baseline,
)


def main() -> None:
    if len(sys.argv) != 4:
        print("usage: python scripts/train_baseline.py <repo_path> <owner> <repo_name>")
        raise SystemExit(1)

    repo_path, owner, repo_name = sys.argv[1], sys.argv[2], sys.argv[3]

    load_dotenv()
    token = os.environ["GITHUB_TOKEN"]

    frame = build_training_dataset(repo_path, owner, repo_name, token)
    train_frame, test_frame = chronological_train_test_split(frame)

    print(f"dataset rows: {len(frame)} (positive: {frame['label'].sum()})")
    print(f"train rows: {len(train_frame)} (positive: {train_frame['label'].sum()})")
    print(f"test rows: {len(test_frame)} (positive: {test_frame['label'].sum()})")

    model = train_logistic_regression_baseline(train_frame)
    result = evaluate_model(model, test_frame)

    print(f"precision: {result.precision:.3f}")
    print(f"recall: {result.recall:.3f}")
    print(f"f1: {result.f1:.3f}")
    print(f"roc_auc: {result.roc_auc:.3f}")
    print(f"pr_auc: {result.pr_auc:.3f}")
    print(f"confusion_matrix: {result.confusion_matrix}")


if __name__ == "__main__":
    main()
