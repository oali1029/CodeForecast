"""Tunes a classification threshold per model and compares it to the default 0.5 cutoff.

Usage:
    python scripts/tune_threshold.py <repo_path> <owner> <repo_name>

The threshold is selected on a validation split carved out of the
training data, never the test set (see
src/codeforecast/models/threshold.py). ROC-AUC and PR-AUC do not depend
on threshold and are expected to be identical between the default and
tuned rows for a given model; only precision, recall, and F1 should
differ.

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
    select_best_f1_threshold,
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
        print("usage: python scripts/tune_threshold.py <repo_path> <owner> <repo_name>")
        raise SystemExit(1)

    repo_path, owner, repo_name = sys.argv[1], sys.argv[2], sys.argv[3]

    load_dotenv()
    token = os.environ["GITHUB_TOKEN"]

    frame = build_training_dataset(repo_path, owner, repo_name, token)
    train_frame, test_frame = chronological_train_test_split(frame, test_size=0.2)
    sub_train_frame, validation_frame = chronological_train_test_split(train_frame, test_size=0.2)

    print(f"sub_train rows: {len(sub_train_frame)} (positive: {sub_train_frame['label'].sum()})")
    print(f"validation rows: {len(validation_frame)} (positive: {validation_frame['label'].sum()})")
    print(f"test rows: {len(test_frame)} (positive: {test_frame['label'].sum()})")
    print()
    header = (
        f"{'model':<28} {'threshold':>9} {'precision':>9} {'recall':>9} "
        f"{'f1':>9} {'roc_auc':>9} {'pr_auc':>9}"
    )
    print(header)

    for name, train_fn in MODELS.items():
        validation_model = train_fn(sub_train_frame)
        threshold = select_best_f1_threshold(validation_model, validation_frame)

        final_model = train_fn(train_frame)
        default_result = evaluate_model(final_model, test_frame, threshold=0.5)
        tuned_result = evaluate_model(final_model, test_frame, threshold=threshold)

        for label, display_threshold, result in (
            (f"{name} (default)", 0.5, default_result),
            (f"{name} (tuned)", threshold, tuned_result),
        ):
            print(
                f"{label:<28} {display_threshold:>9.3f} {result.precision:>9.3f} "
                f"{result.recall:>9.3f} {result.f1:>9.3f} {result.roc_auc:>9.3f} "
                f"{result.pr_auc:>9.3f}"
            )


if __name__ == "__main__":
    main()
