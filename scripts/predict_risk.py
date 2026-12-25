"""Predicts defect risk for a single, already-committed commit.

Usage:
    python scripts/predict_risk.py <repo_path> <owner> <repo_name> <commit_hash>

Requires a model already trained via scripts/train_production_model.py,
and GITHUB_TOKEN set in a .env file or the environment.
"""

from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

from codeforecast.explain import explain_prediction
from codeforecast.models import load_model_bundle, predict_commit_risk

MODEL_DIRECTORY = "models"


def main() -> None:
    if len(sys.argv) != 5:
        print(
            "usage: python scripts/predict_risk.py "
            "<repo_path> <owner> <repo_name> <commit_hash>"
        )
        raise SystemExit(1)

    repo_path, owner, repo_name, commit_hash = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]

    load_dotenv()
    token = os.environ["GITHUB_TOKEN"]

    bundle = load_model_bundle(MODEL_DIRECTORY)
    prediction = predict_commit_risk(repo_path, owner, repo_name, token, commit_hash, bundle)

    print(f"commit: {prediction.commit_hash}")
    print(f"predicted probability: {prediction.probability:.3f}")
    print(f"threshold: {prediction.threshold:.3f}")
    print(f"high risk: {prediction.is_high_risk}")

    if bundle.model_type == "logistic_regression":
        print("\nprimary risk factors (log-odds contribution):")
        for contribution in explain_prediction(bundle, prediction.features):
            direction = "increases risk" if contribution.contribution > 0 else "decreases risk"
            print(
                f"  {contribution.feature_name}={contribution.value} "
                f"({contribution.contribution:+.3f}, {direction})"
            )


if __name__ == "__main__":
    main()
