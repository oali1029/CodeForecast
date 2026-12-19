from datetime import UTC, datetime

from codeforecast.collection import CommitRecord
from codeforecast.features import extract_commit_features


def _make_commit(
    files_changed: tuple[str, ...],
    insertions: int = 0,
    deletions: int = 0,
    message: str = "",
) -> CommitRecord:
    return CommitRecord(
        commit_hash="abc123",
        author_name="Test User",
        author_email="test@example.com",
        authored_datetime=datetime(2024, 1, 1, tzinfo=UTC),
        message=message,
        parent_hashes=("parent1",),
        files_changed=files_changed,
        insertions=insertions,
        deletions=deletions,
    )


def test_churn_is_sum_of_insertions_and_deletions() -> None:
    commit = _make_commit(files_changed=("a.py",), insertions=10, deletions=4)

    features = extract_commit_features(commit)

    assert features.lines_added == 10
    assert features.lines_deleted == 4
    assert features.churn == 14


def test_files_changed_count_matches_file_list() -> None:
    commit = _make_commit(files_changed=("a.py", "b.py", "c.py"))

    features = extract_commit_features(commit)

    assert features.files_changed_count == 3


def test_message_length_matches_message() -> None:
    commit = _make_commit(files_changed=("a.py",), message="fix null check")

    features = extract_commit_features(commit)

    assert features.message_length == len("fix null check")


def test_detects_test_file_by_directory() -> None:
    commit = _make_commit(files_changed=("src/app.py", "tests/test_app.py"))

    features = extract_commit_features(commit)

    assert features.modifies_test_file is True


def test_detects_test_file_by_filename_prefix() -> None:
    commit = _make_commit(files_changed=("test_app.py",))

    features = extract_commit_features(commit)

    assert features.modifies_test_file is True


def test_does_not_flag_non_test_file_containing_test_substring() -> None:
    commit = _make_commit(files_changed=("src/latest_results.py",))

    features = extract_commit_features(commit)

    assert features.modifies_test_file is False
