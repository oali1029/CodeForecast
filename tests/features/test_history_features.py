from datetime import UTC, datetime, timedelta

from codeforecast.collection import CommitRecord
from codeforecast.features import extract_history_features

_EPOCH = datetime(2024, 1, 1, tzinfo=UTC)


def _make_commit(
    commit_hash: str,
    files_changed: tuple[str, ...],
    day: int,
    author_email: str = "alice@example.com",
) -> CommitRecord:
    return CommitRecord(
        commit_hash=commit_hash,
        author_name=author_email,
        author_email=author_email,
        authored_datetime=_EPOCH + timedelta(days=day),
        message="",
        parent_hashes=("parent",),
        files_changed=files_changed,
        insertions=1,
        deletions=0,
    )


def test_first_touch_of_a_file_has_no_history() -> None:
    commits = [_make_commit("c1", ("a.py",), day=0)]

    results = extract_history_features(commits, label_by_hash={})

    result = results[0]
    assert result.max_file_age_days == 0.0
    assert result.max_prior_modifications == 0
    assert result.max_prior_contributors == 0
    assert result.max_prior_defect_count == 0


def test_second_touch_reflects_prior_history() -> None:
    commits = [
        _make_commit("c1", ("a.py",), day=0),
        _make_commit("c2", ("a.py",), day=5),
    ]

    results = extract_history_features(commits, label_by_hash={})

    second = results[1]
    assert second.max_file_age_days == 5.0
    assert second.max_prior_modifications == 1
    assert second.max_prior_contributors == 1


def test_different_authors_increase_contributor_count() -> None:
    commits = [
        _make_commit("c1", ("a.py",), day=0, author_email="alice@example.com"),
        _make_commit("c2", ("a.py",), day=1, author_email="bob@example.com"),
        _make_commit("c3", ("a.py",), day=2, author_email="carol@example.com"),
    ]

    results = extract_history_features(commits, label_by_hash={})

    assert results[2].max_prior_contributors == 2


def test_aggregation_across_files_in_one_commit_uses_maximum() -> None:
    commits = [
        _make_commit("c1", ("a.py",), day=0),
        _make_commit("c2", ("a.py",), day=1),
        _make_commit("c3", ("a.py",), day=2),
        _make_commit("c4", ("b.py",), day=3),
        # c5 touches both a.py (heavily modified) and b.py (barely modified).
        _make_commit("c5", ("a.py", "b.py"), day=4),
    ]

    results = extract_history_features(commits, label_by_hash={})

    assert results[4].max_prior_modifications == 3
    assert results[4].max_file_age_days == 4.0


def test_defect_count_only_increments_for_confirmed_defective_commits() -> None:
    commits = [
        _make_commit("c1", ("a.py",), day=0),  # labeled defective
        _make_commit("c2", ("a.py",), day=1),  # excluded, no label
        _make_commit("c3", ("a.py",), day=2),  # labeled clean
        _make_commit("c4", ("a.py",), day=3),
    ]
    label_by_hash = {"c1": 1, "c3": 0}

    results = extract_history_features(commits, label_by_hash)

    assert results[3].max_prior_defect_count == 1
    assert results[3].max_prior_modifications == 3
