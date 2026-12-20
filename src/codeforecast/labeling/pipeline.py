"""Assembles the full defect labeling pipeline described in
docs/labeling-methodology.md.

Combines GitHub-resolved bug-fix commits, blame-traced bug-introducing
commits, and the full commit history to assign each commit a label or an
explicit exclusion reason. Priority when a commit qualifies for more than
one category: a bug-introducing finding always wins, since it is direct
evidence, even if that commit also happens to be automated or itself a
fix commit for a different bug.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from codeforecast.collection import CommitRecord, collect_commits
from codeforecast.labeling.blame import find_bug_introducing_commits_for_many
from codeforecast.labeling.github_api import fetch_bug_fix_merge_commits

_AUTOMATED_AUTHOR_MARKERS = ("bot", "dependabot")
_AUTOMATED_MESSAGE_PREFIXES = ("bump ", "chore(deps)")


@dataclass(frozen=True)
class LabeledCommit:
    commit_hash: str
    label: int  # 1 = defect-introducing, 0 = clean


@dataclass(frozen=True)
class LabelingSummary:
    total_commits: int
    bug_fix_commits_resolved: int
    bug_introducing_commits: int
    excluded_as_fix_commit: int
    excluded_automated: int
    excluded_right_censored: int
    labeled: list[LabeledCommit] = field(default_factory=list)


def build_labeled_dataset(
    repo_path: str | Path, owner: str, repo_name: str, token: str
) -> LabelingSummary:
    commits = collect_commits(repo_path)
    bug_fixes = fetch_bug_fix_merge_commits(owner, repo_name, token)
    fix_shas = [fix.merge_commit_sha for fix in bug_fixes]

    blame_results = find_bug_introducing_commits_for_many(repo_path, fix_shas)
    introducing_shas: set[str] = set()
    for result in blame_results:
        introducing_shas.update(result.bug_introducing_shas)

    fix_sha_set = set(fix_shas)
    commits_by_hash = {commit.commit_hash: commit for commit in commits}
    censor_cutoff = _censor_cutoff(commits_by_hash, fix_sha_set)

    labeled: list[LabeledCommit] = []
    excluded_as_fix_commit = 0
    excluded_automated = 0
    excluded_right_censored = 0

    for commit in commits:
        if commit.commit_hash in introducing_shas:
            labeled.append(LabeledCommit(commit.commit_hash, label=1))
        elif commit.commit_hash in fix_sha_set:
            excluded_as_fix_commit += 1
        elif _is_automated_commit(commit):
            excluded_automated += 1
        elif censor_cutoff is not None and commit.authored_datetime > censor_cutoff:
            excluded_right_censored += 1
        else:
            labeled.append(LabeledCommit(commit.commit_hash, label=0))

    return LabelingSummary(
        total_commits=len(commits),
        bug_fix_commits_resolved=len(bug_fixes),
        bug_introducing_commits=len(introducing_shas),
        excluded_as_fix_commit=excluded_as_fix_commit,
        excluded_automated=excluded_automated,
        excluded_right_censored=excluded_right_censored,
        labeled=labeled,
    )


def _censor_cutoff(
    commits_by_hash: dict[str, CommitRecord], fix_sha_set: set[str]
) -> datetime | None:
    fix_dates = [
        commits_by_hash[sha].authored_datetime for sha in fix_sha_set if sha in commits_by_hash
    ]
    return max(fix_dates) if fix_dates else None


def _is_automated_commit(commit: CommitRecord) -> bool:
    author = commit.author_name.lower()
    email = commit.author_email.lower()
    if any(marker in author or marker in email for marker in _AUTOMATED_AUTHOR_MARKERS):
        return True
    message = commit.message.lower()
    return any(message.startswith(prefix) for prefix in _AUTOMATED_MESSAGE_PREFIXES)
