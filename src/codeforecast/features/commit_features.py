"""Derives per-commit change features from collected commit metadata.

This covers only features computable from a single commit in isolation.
Features that require the full repository history (file age, prior
modification count, contributor count, historical defect frequency) are
out of scope here and belong to a later, history-aware extraction stage.
"""

from __future__ import annotations

from dataclasses import dataclass

from codeforecast.collection import CommitRecord


@dataclass(frozen=True)
class CommitFeatures:
    commit_hash: str
    lines_added: int
    lines_deleted: int
    churn: int
    files_changed_count: int
    message_length: int
    modifies_test_file: bool


def extract_commit_features(commit: CommitRecord) -> CommitFeatures:
    return CommitFeatures(
        commit_hash=commit.commit_hash,
        lines_added=commit.insertions,
        lines_deleted=commit.deletions,
        churn=commit.insertions + commit.deletions,
        files_changed_count=len(commit.files_changed),
        message_length=len(commit.message),
        modifies_test_file=any(_is_test_file(path) for path in commit.files_changed),
    )


def _is_test_file(path: str) -> bool:
    """Heuristic test-file detection based on common naming conventions.

    This is a path-pattern heuristic, not a parse of build/test configuration,
    and can miss or misclassify unconventional layouts.
    """
    normalized = path.replace("\\", "/").lower()
    segments = normalized.split("/")
    file_name = segments[-1]
    return (
        "test" in segments[:-1]
        or "tests" in segments[:-1]
        or file_name.startswith("test_")
        or file_name.endswith("_test.py")
        or file_name.endswith(".test.py")
    )
