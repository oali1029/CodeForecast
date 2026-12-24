from pathlib import Path
from typing import Any

import numpy as np
import pytest
from git import Actor, Repo

from codeforecast.labeling import pipeline as labeling_pipeline
from codeforecast.labeling.github_api import BugFixCommit
from codeforecast.models.persistence import ModelBundle
from codeforecast.models.predict import predict_commit_risk

_DAY = 86400


class _StubModel:
    """Returns a fixed probability regardless of input, for predictable assertions."""

    def __init__(self, probability: float) -> None:
        self._probability = probability

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.array([[1 - self._probability, self._probability]] * len(x))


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


def _bundle(probability: float, threshold: float = 0.5) -> ModelBundle:
    return ModelBundle(
        model=_StubModel(probability),
        threshold=threshold,
        feature_columns=[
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
        ],
        model_type="stub",
        trained_at="2026-01-01T00:00:00+00:00",
        source_repo="owner/repo",
    )


def _mock_no_fixes(owner: str, repo_name: str, token: str) -> list[BugFixCommit]:
    return []


def test_predict_commit_risk_reports_probability_and_features(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    first_sha = _commit_file(repo, tmp_path, "a.py", "line\n", "add a.py", 1_000 * _DAY)
    target_sha = _commit_file(
        repo, tmp_path, "a.py", "line\nmore\n", "touch a.py again", 1_005 * _DAY
    )

    monkeypatch.setattr(labeling_pipeline, "fetch_bug_fix_merge_commits", _mock_no_fixes)

    prediction = predict_commit_risk(
        tmp_path, "owner", "repo", "token", target_sha, _bundle(probability=0.9, threshold=0.5)
    )

    assert prediction.commit_hash == target_sha
    assert prediction.probability == pytest.approx(0.9)
    assert prediction.is_high_risk is True
    assert prediction.features["max_prior_modifications"] == 1
    assert first_sha != target_sha


def test_predict_commit_risk_respects_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    target_sha = _commit_file(repo, tmp_path, "a.py", "line\n", "add a.py", 1_000 * _DAY)

    monkeypatch.setattr(labeling_pipeline, "fetch_bug_fix_merge_commits", _mock_no_fixes)

    prediction = predict_commit_risk(
        tmp_path, "owner", "repo", "token", target_sha, _bundle(probability=0.3, threshold=0.5)
    )

    assert prediction.is_high_risk is False


def test_predict_commit_risk_raises_for_unknown_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = _init_repo(tmp_path)
    _commit_file(repo, tmp_path, "a.py", "line\n", "add a.py", 1_000 * _DAY)

    monkeypatch.setattr(labeling_pipeline, "fetch_bug_fix_merge_commits", _mock_no_fixes)

    with pytest.raises(ValueError, match="not found"):
        predict_commit_risk(
            tmp_path, "owner", "repo", "token", "0" * 40, _bundle(probability=0.5)
        )
