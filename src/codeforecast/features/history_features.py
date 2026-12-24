"""Derives history-aware features that require the full commit history.

Unlike per-commit features (codeforecast.features.commit_features), these
need the complete, chronologically-ordered commit list and prior defect
labels to compute. Features for a given commit are derived only from
strictly earlier commits - using later commits would leak information
the real-world system would not have at prediction time, the same
leakage concern that motivates the chronological train/test split
elsewhere in this project.

A commit can touch several files; each feature aggregates across a
commit's changed files using the maximum, not the sum or mean. The
riskiest touched file is a more defensible, explainable signal than a
magnitude that conflates how many files were touched with how risky each
one is.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from codeforecast.collection import CommitRecord

_SECONDS_PER_DAY = 86400


@dataclass(frozen=True)
class HistoryFeatures:
    commit_hash: str
    max_file_age_days: float
    max_prior_modifications: int
    max_prior_contributors: int
    max_prior_defect_count: int


def extract_history_features(
    commits_oldest_first: list[CommitRecord], label_by_hash: dict[str, int]
) -> list[HistoryFeatures]:
    """Computes history-aware features for each commit, in order.

    commits_oldest_first must already be sorted chronologically ascending:
    features for commits_oldest_first[i] are computed from the state
    built up by commits_oldest_first[0:i] only. label_by_hash should come
    from the labeling pipeline; commits absent from it (excluded as fix,
    automated, or right-censored) are included in modification and
    contributor history, since those are real past events, but never
    increment defect history, since we have no defect evidence for them
    either way.
    """
    file_first_seen: dict[str, datetime] = {}
    file_modification_count: dict[str, int] = {}
    file_contributors: dict[str, set[str]] = {}
    file_defect_count: dict[str, int] = {}

    results: list[HistoryFeatures] = []

    for commit in commits_oldest_first:
        if not commit.files_changed:
            results.append(HistoryFeatures(commit.commit_hash, 0.0, 0, 0, 0))
            continue

        ages = []
        modifications = []
        contributors = []
        defect_counts = []

        for file_path in commit.files_changed:
            first_seen = file_first_seen.get(file_path)
            age_days = (
                (commit.authored_datetime - first_seen).total_seconds() / _SECONDS_PER_DAY
                if first_seen is not None
                else 0.0
            )
            ages.append(age_days)
            modifications.append(file_modification_count.get(file_path, 0))
            contributors.append(len(file_contributors.get(file_path, ())))
            defect_counts.append(file_defect_count.get(file_path, 0))

        results.append(
            HistoryFeatures(
                commit_hash=commit.commit_hash,
                max_file_age_days=max(ages),
                max_prior_modifications=max(modifications),
                max_prior_contributors=max(contributors),
                max_prior_defect_count=max(defect_counts),
            )
        )

        is_defective = label_by_hash.get(commit.commit_hash) == 1
        for file_path in commit.files_changed:
            file_first_seen.setdefault(file_path, commit.authored_datetime)
            file_modification_count[file_path] = file_modification_count.get(file_path, 0) + 1
            file_contributors.setdefault(file_path, set()).add(commit.author_email)
            if is_defective:
                file_defect_count[file_path] = file_defect_count.get(file_path, 0) + 1

    return results
