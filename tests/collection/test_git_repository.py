from pathlib import Path

from git import Repo

from codeforecast.collection import collect_commits


def _commit_file(repo: Repo, path: Path, name: str, content: str, message: str) -> str:
    file_path = path / name
    file_path.write_text(content)
    repo.index.add([str(file_path)])
    commit = repo.index.commit(message)
    return commit.hexsha


def test_collect_commits_returns_linear_history(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()

    first_hash = _commit_file(repo, tmp_path, "a.txt", "line1\n", "add a.txt")
    second_hash = _commit_file(repo, tmp_path, "a.txt", "line1\nline2\n", "extend a.txt")

    commits = collect_commits(tmp_path)

    assert [c.commit_hash for c in commits] == [second_hash, first_hash]

    latest = commits[0]
    assert latest.files_changed == ("a.txt",)
    assert latest.insertions == 1
    assert latest.deletions == 0
    assert latest.parent_hashes == (first_hash,)
    assert not latest.is_merge
    assert latest.author_email == "test@example.com"
    assert latest.message == "extend a.txt"


def test_collect_commits_detects_merge(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()

    _commit_file(repo, tmp_path, "a.txt", "base\n", "base commit")

    repo.git.checkout("-b", "feature")
    _commit_file(repo, tmp_path, "b.txt", "feature\n", "add feature file")

    repo.git.checkout("master")
    _commit_file(repo, tmp_path, "c.txt", "main\n", "add main file")

    repo.git.merge("feature", "--no-ff", "-m", "merge feature into master")
    merge_hash = repo.head.commit.hexsha

    commits = collect_commits(tmp_path)
    merge_record = next(c for c in commits if c.commit_hash == merge_hash)

    assert merge_record.is_merge
    assert len(merge_record.parent_hashes) == 2


def test_collect_commits_respects_max_count(tmp_path: Path) -> None:
    repo = Repo.init(tmp_path)
    repo.config_writer().set_value("user", "name", "Test User").release()
    repo.config_writer().set_value("user", "email", "test@example.com").release()

    _commit_file(repo, tmp_path, "a.txt", "1\n", "first")
    _commit_file(repo, tmp_path, "a.txt", "1\n2\n", "second")
    _commit_file(repo, tmp_path, "a.txt", "1\n2\n3\n", "third")

    commits = collect_commits(tmp_path, max_count=2)

    assert len(commits) == 2
    assert commits[0].message == "third"
