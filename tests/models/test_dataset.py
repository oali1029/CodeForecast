from pathlib import Path

import pytest
from git import Actor, Repo

from codeforecast.labeling import pipeline as labeling_pipeline
from codeforecast.labeling.github_api import BugFixCommit
from codeforecast.models import build_training_dataset

_DAY = 86400


def _init_repo(tmp_path: Path) -> Repo:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()
    return repo


def _commit_file(
    repo: Repo, root: Path, name: str, content: str, message: str, timestamp: int
) -> str:
    file_path = root / name
    file_path.write_text(content)
    repo.index.add([str(file_path)])
    date = f"{timestamp} +0000"
    actor = Actor("Test User", "test@example.com")
    commit = repo.index.commit(
        message, author_date=date, commit_date=date, author=actor, committer=actor
    )
    return commit.hexsha


def _mock_single_fix(fix_sha: str):
    fix = BugFixCommit(issue_number=1, pull_request_number=1, merge_commit_sha=fix_sha)
    return lambda owner, repo_name, token: [fix]


def test_dataset_excludes_unlabeled_commits_and_orders_chronologically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    introducing_sha = _commit_file(repo, tmp_path, "a.py", "buggy\n", "add a.py", 1_000 * _DAY)
    clean_sha = _commit_file(repo, tmp_path, "b.py", "clean\n", "add b.py", 1_005 * _DAY)
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)

    monkeypatch.setattr(
        labeling_pipeline, "fetch_bug_fix_merge_commits", _mock_single_fix(fix_sha)
    )

    frame = build_training_dataset(tmp_path, "owner", "repo", "token")

    assert list(frame.columns) == [
        "commit_hash",
        "authored_datetime",
        "lines_added",
        "lines_deleted",
        "churn",
        "files_changed_count",
        "message_length",
        "modifies_test_file",
        "max_file_age_days",
        "max_prior_modifications",
        "max_prior_contributors",
        "max_prior_defect_count",
        "label",
    ]
    assert fix_sha not in set(frame["commit_hash"])
    assert list(frame["commit_hash"]) == [introducing_sha, clean_sha]
    assert list(frame["label"]) == [1, 0]
    assert frame["authored_datetime"].is_monotonic_increasing
