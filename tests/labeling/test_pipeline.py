from pathlib import Path

import pytest
from git import Actor, Repo

from codeforecast.labeling import pipeline
from codeforecast.labeling.github_api import BugFixCommit

_DAY = 86400


def _init_repo(tmp_path: Path) -> Repo:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()
    return repo


def _commit_file(
    repo: Repo,
    root: Path,
    name: str,
    content: str,
    message: str,
    timestamp: int,
    author_name: str = "Test User",
    author_email: str = "test@example.com",
) -> str:
    file_path = root / name
    file_path.write_text(content)
    repo.index.add([str(file_path)])
    date = f"{timestamp} +0000"
    actor = Actor(author_name, author_email)
    commit = repo.index.commit(
        message,
        author_date=date,
        commit_date=date,
        author=actor,
        committer=actor,
    )
    return commit.hexsha


def _mock_fetch(bug_fixes: list[BugFixCommit]):
    return lambda owner, repo_name, token: bug_fixes


def _single_fix_mock(fix_sha: str):
    fix = BugFixCommit(issue_number=1, pull_request_number=1, merge_commit_sha=fix_sha)
    return _mock_fetch([fix])


def test_bug_introducing_commit_gets_label_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    introducing_sha = _commit_file(repo, tmp_path, "a.py", "buggy\n", "add a.py", 1_000 * _DAY)
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)

    monkeypatch.setattr(pipeline, "fetch_bug_fix_merge_commits", _single_fix_mock(fix_sha))

    summary = pipeline.build_labeled_dataset(tmp_path, "owner", "repo", "token")

    assert summary.total_commits == 2
    assert summary.bug_fix_commits_resolved == 1
    assert summary.bug_introducing_commits == 1
    assert summary.excluded_as_fix_commit == 1
    assert summary.labeled == [pipeline.LabeledCommit(introducing_sha, label=1)]


def test_unrelated_commit_before_cutoff_is_labeled_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    introducing_sha = _commit_file(repo, tmp_path, "a.py", "buggy\n", "add a.py", 1_000 * _DAY)
    clean_sha = _commit_file(repo, tmp_path, "b.py", "clean\n", "add b.py", 1_005 * _DAY)
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)

    monkeypatch.setattr(pipeline, "fetch_bug_fix_merge_commits", _single_fix_mock(fix_sha))

    summary = pipeline.build_labeled_dataset(tmp_path, "owner", "repo", "token")

    labels_by_sha = {lc.commit_hash: lc.label for lc in summary.labeled}
    assert labels_by_sha[introducing_sha] == 1
    assert labels_by_sha[clean_sha] == 0


def test_commit_after_last_known_fix_is_right_censored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "buggy\n", "add a.py", 1_000 * _DAY)
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)
    too_recent_sha = _commit_file(
        repo, tmp_path, "c.py", "new\n", "unrelated recent work", 1_020 * _DAY
    )

    monkeypatch.setattr(pipeline, "fetch_bug_fix_merge_commits", _single_fix_mock(fix_sha))

    summary = pipeline.build_labeled_dataset(tmp_path, "owner", "repo", "token")

    assert summary.excluded_right_censored == 1
    assert too_recent_sha not in {lc.commit_hash for lc in summary.labeled}


def test_automated_commit_is_excluded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = _init_repo(tmp_path)
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)
    bot_sha = _commit_file(
        repo,
        tmp_path,
        "deps.txt",
        "pkg==2\n",
        "Bump pkg from 1 to 2",
        1_005 * _DAY,
        author_name="dependabot[bot]",
        author_email="dependabot[bot]@users.noreply.github.com",
    )

    monkeypatch.setattr(pipeline, "fetch_bug_fix_merge_commits", _single_fix_mock(fix_sha))

    summary = pipeline.build_labeled_dataset(tmp_path, "owner", "repo", "token")

    assert summary.excluded_automated == 1
    assert bot_sha not in {lc.commit_hash for lc in summary.labeled}


def test_bug_introducing_commit_is_labeled_even_if_automated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    bot_introducing_sha = _commit_file(
        repo,
        tmp_path,
        "a.py",
        "buggy\n",
        "Bump pkg from 1 to 2",
        1_000 * _DAY,
        author_name="dependabot[bot]",
        author_email="dependabot[bot]@users.noreply.github.com",
    )
    fix_sha = _commit_file(repo, tmp_path, "a.py", "fixed\n", "fix bug", 1_010 * _DAY)

    monkeypatch.setattr(pipeline, "fetch_bug_fix_merge_commits", _single_fix_mock(fix_sha))

    summary = pipeline.build_labeled_dataset(tmp_path, "owner", "repo", "token")

    assert summary.excluded_automated == 0
    labels_by_sha = {lc.commit_hash: lc.label for lc in summary.labeled}
    assert labels_by_sha[bot_introducing_sha] == 1
