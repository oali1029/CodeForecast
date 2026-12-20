from pathlib import Path

from git import Repo

from codeforecast.labeling import find_bug_introducing_commits


def _init_repo(tmp_path: Path) -> Repo:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()
    return repo


def _commit_file(repo: Repo, root: Path, name: str, content: str, message: str) -> str:
    file_path = root / name
    file_path.write_text(content)
    repo.index.add([str(file_path)])
    return repo.index.commit(message).hexsha


def test_finds_commit_that_introduced_a_modified_line(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    introducing_sha = _commit_file(repo, tmp_path, "a.py", "line1\nbuggy\nline3\n", "add file")
    fix_sha = _commit_file(repo, tmp_path, "a.py", "line1\nfixed\nline3\n", "fix bug")

    result = find_bug_introducing_commits(tmp_path, fix_sha)

    assert result.skipped_reason is None
    assert result.bug_introducing_shas == (introducing_sha,)


def test_whitespace_only_change_resolves_to_nothing(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "line1\nline2\nline3\n", "add file")
    whitespace_fix_sha = _commit_file(repo, tmp_path, "a.py", "line1 \nline2\nline3\n", "reformat")

    result = find_bug_introducing_commits(tmp_path, whitespace_fix_sha)

    assert result.skipped_reason is None
    assert result.bug_introducing_shas == ()


def test_pure_addition_resolves_to_nothing(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "line1\nline2\n", "add file")
    addition_sha = _commit_file(repo, tmp_path, "a.py", "line1\nline2\nline3\n", "append line")

    result = find_bug_introducing_commits(tmp_path, addition_sha)

    assert result.skipped_reason is None
    assert result.bug_introducing_shas == ()


def test_merge_commit_is_skipped(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "base\n", "base commit")

    repo.git.checkout("-b", "feature")
    _commit_file(repo, tmp_path, "b.py", "feature\n", "add feature file")

    repo.git.checkout("master")
    _commit_file(repo, tmp_path, "c.py", "main\n", "add main file")

    repo.git.merge("feature", "--no-ff", "-m", "merge feature into master")
    merge_sha = repo.head.commit.hexsha

    result = find_bug_introducing_commits(tmp_path, merge_sha)

    assert result.skipped_reason is not None
    assert result.bug_introducing_shas == ()


def test_root_commit_is_skipped(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    root_sha = _commit_file(repo, tmp_path, "a.py", "line1\n", "initial commit")

    result = find_bug_introducing_commits(tmp_path, root_sha)

    assert result.skipped_reason is not None
    assert result.bug_introducing_shas == ()


def test_unresolvable_sha_is_skipped(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "line1\n", "initial commit")

    result = find_bug_introducing_commits(tmp_path, "f" * 40)

    assert result.skipped_reason is not None
    assert result.bug_introducing_shas == ()


def test_fix_spanning_two_files_resolves_both_introducing_commits(tmp_path: Path) -> None:
    repo = _init_repo(tmp_path)
    x_sha = _commit_file(repo, tmp_path, "x.py", "x1\nx2\n", "add x.py")
    y_sha = _commit_file(repo, tmp_path, "y.py", "y1\ny2\n", "add y.py")

    (tmp_path / "x.py").write_text("x1\nx2_fixed\n")
    (tmp_path / "y.py").write_text("y1\ny2_fixed\n")
    repo.index.add([str(tmp_path / "x.py"), str(tmp_path / "y.py")])
    fix_sha = repo.index.commit("fix both files").hexsha

    result = find_bug_introducing_commits(tmp_path, fix_sha)

    assert result.skipped_reason is None
    assert set(result.bug_introducing_shas) == {x_sha, y_sha}
