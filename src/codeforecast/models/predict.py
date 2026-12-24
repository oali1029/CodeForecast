"""Predicts defect risk for a single, already-committed commit.

This is the production inference path, kept separate from the
experimentation scripts that train and compare models. It deliberately
does not take a shortcut on history-aware features: max_prior_defect_count
depends on which earlier commits are already known to be defect-introducing,
which requires running the full labeling pipeline (GitHub API resolution and
blame-tracing) over the repository's history, not just a local `git log`.
This makes a single prediction accurate but not low-latency - a precomputed
history store would be the fix, and is out of scope here.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from codeforecast.collection import collect_commits
from codeforecast.features import extract_commit_features, extract_history_features
from codeforecast.labeling import build_labeled_dataset
from codeforecast.models.persistence import ModelBundle


@dataclass(frozen=True)
class RiskPrediction:
    commit_hash: str
    probability: float
    threshold: float
    is_high_risk: bool
    features: dict[str, float]


def predict_commit_risk(
    repo_path: str | Path,
    owner: str,
    repo_name: str,
    token: str,
    commit_hash: str,
    bundle: ModelBundle,
) -> RiskPrediction:
    commits = collect_commits(repo_path)
    target_commit = next(
        (commit for commit in commits if commit.commit_hash == commit_hash), None
    )
    if target_commit is None:
        raise ValueError(f"commit {commit_hash} not found in {repo_path}")

    commits_oldest_first = sorted(commits, key=lambda commit: commit.authored_datetime)
    summary = build_labeled_dataset(repo_path, owner, repo_name, token)
    label_by_hash = {labeled.commit_hash: labeled.label for labeled in summary.labeled}

    history_by_hash = {
        history.commit_hash: history
        for history in extract_history_features(commits_oldest_first, label_by_hash)
    }

    commit_features = extract_commit_features(target_commit)
    history_features = history_by_hash[commit_hash]

    features = {
        "lines_added": commit_features.lines_added,
        "lines_deleted": commit_features.lines_deleted,
        "churn": commit_features.churn,
        "files_changed_count": commit_features.files_changed_count,
        "message_length": commit_features.message_length,
        "modifies_test_file": int(commit_features.modifies_test_file),
        "max_file_age_days": history_features.max_file_age_days,
        "max_prior_modifications": history_features.max_prior_modifications,
        "max_prior_contributors": history_features.max_prior_contributors,
        "max_prior_defect_count": history_features.max_prior_defect_count,
    }

    row = pd.DataFrame([features])[bundle.feature_columns]
    probability = float(bundle.model.predict_proba(row)[0, 1])

    return RiskPrediction(
        commit_hash=commit_hash,
        probability=probability,
        threshold=bundle.threshold,
        is_high_risk=probability >= bundle.threshold,
        features=features,
    )
