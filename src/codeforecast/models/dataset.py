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
from codeforecast.features import extract_commit_features
from codeforecast.labeling import build_labeled_dataset


def build_training_dataset(
    repo_path: str | Path, owner: str, repo_name: str, token: str
) -> pd.DataFrame:
    commits = collect_commits(repo_path)
    summary = build_labeled_dataset(repo_path, owner, repo_name, token)
    label_by_hash = {labeled.commit_hash: labeled.label for labeled in summary.labeled}

    rows = []
    for commit in commits:
        label = label_by_hash.get(commit.commit_hash)
        if label is None:
            continue

        features = extract_commit_features(commit)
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
                "label": label,
            }
        )

    frame = pd.DataFrame(rows)
    return frame.sort_values("authored_datetime").reset_index(drop=True)
