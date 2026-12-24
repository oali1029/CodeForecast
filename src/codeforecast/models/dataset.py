"""Assembles the feature and label table used for model training.

Joins per-commit features (codeforecast.features) with the labels the
labeling pipeline (codeforecast.labeling) actually assigned. Commits the
labeling pipeline excluded - because they are fix commits, automated
commits, or right-censored - have no label and are not part of the
training dataset.

Rows are ordered chronologically (oldest first), not shuffled, because
defect prediction must simulate predicting future commits from past
ones; a random split elsewhere in the pipeline would otherwise leak
information from later commits into training.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from codeforecast.collection import collect_commits
from codeforecast.features import extract_commit_features, extract_history_features
from codeforecast.labeling import build_labeled_dataset


def build_training_dataset(
    repo_path: str | Path, owner: str, repo_name: str, token: str
) -> pd.DataFrame:
    commits = collect_commits(repo_path)
    commits_oldest_first = sorted(commits, key=lambda commit: commit.authored_datetime)

    summary = build_labeled_dataset(repo_path, owner, repo_name, token)
    label_by_hash = {labeled.commit_hash: labeled.label for labeled in summary.labeled}

    history_by_hash = {
        history.commit_hash: history
        for history in extract_history_features(commits_oldest_first, label_by_hash)
    }

    rows = []
    for commit in commits:
        label = label_by_hash.get(commit.commit_hash)
        if label is None:
            continue

        features = extract_commit_features(commit)
        history = history_by_hash[commit.commit_hash]
        rows.append(
            {
                "commit_hash": features.commit_hash,
                "authored_datetime": commit.authored_datetime,
                "lines_added": features.lines_added,
                "lines_deleted": features.lines_deleted,
                "churn": features.churn,
                "files_changed_count": features.files_changed_count,
                "message_length": features.message_length,
                "modifies_test_file": int(features.modifies_test_file),
                "max_file_age_days": history.max_file_age_days,
                "max_prior_modifications": history.max_prior_modifications,
                "max_prior_contributors": history.max_prior_contributors,
                "max_prior_defect_count": history.max_prior_defect_count,
                "label": label,
            }
        )

    frame = pd.DataFrame(rows)
    return frame.sort_values("authored_datetime").reset_index(drop=True)
