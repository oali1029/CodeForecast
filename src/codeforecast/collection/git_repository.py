"""Collects commit history and metadata from a Git repository."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from git import Commit, Repo


@dataclass(frozen=True)
class CommitRecord:
    """Metadata for a single commit, independent of any downstream feature set."""

    commit_hash: str
    author_name: str
    author_email: str
    authored_datetime: datetime
    message: str
    parent_hashes: tuple[str, ...]
    files_changed: tuple[str, ...]
    insertions: int
    deletions: int

    @property
    def is_merge(self) -> bool:
        return len(self.parent_hashes) > 1


def collect_commits(
    repo_path: str | Path,
    branch: str = "HEAD",
    max_count: int | None = None,
) -> list[CommitRecord]:
    """Returns commit metadata for a branch, newest first.

    Raises git.InvalidGitRepositoryError or git.NoSuchPathError if
    repo_path does not point to a valid Git repository.
    """
    repo = Repo(repo_path)
    commits = repo.iter_commits(branch, max_count=max_count)
    return [_to_commit_record(commit) for commit in commits]


def _to_commit_record(commit: Commit) -> CommitRecord:
    stats = commit.stats
    return CommitRecord(
        commit_hash=commit.hexsha,
        author_name=commit.author.name or "",
        author_email=commit.author.email or "",
        authored_datetime=commit.authored_datetime,
        message=commit.message.strip() if isinstance(commit.message, str) else "",
        parent_hashes=tuple(parent.hexsha for parent in commit.parents),
        files_changed=tuple(stats.files.keys()),
        insertions=stats.total["insertions"],
        deletions=stats.total["deletions"],
    )
