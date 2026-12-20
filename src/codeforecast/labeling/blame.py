"""Traces bug-introducing commits for a bug-fixing commit using git blame.

Implements step 3 of docs/labeling-methodology.md: for each line a fix
commit modifies or removes, find the commit that last touched that line
in the fix commit's parent revision. Lines the fix commit only adds have
no prior line to blame and contribute no candidates - a fix that is purely
additive resolves to zero bug-introducing commits, which is correct, not
a failure. Merge commits and root commits are skipped rather than guessed
at, since blame attribution is ambiguous for both. A merge commit SHA
resolved via the GitHub API can also be unreachable in a local clone (for
example after a history rewrite on the remote); that is skipped too
rather than raised, since it is a data-availability issue, not a bug.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from git import Repo
from git.exc import BadName

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
_BLAME_SHA = re.compile(r"^([0-9a-f]{40}) ")


@dataclass(frozen=True)
class BlameResult:
    fix_commit_sha: str
    bug_introducing_shas: tuple[str, ...]
    skipped_reason: str | None = None


def find_bug_introducing_commits(repo_path: str | Path, fix_commit_sha: str) -> BlameResult:
    repo = Repo(repo_path)
    return _find_bug_introducing_commits(repo, fix_commit_sha)


def find_bug_introducing_commits_for_many(
    repo_path: str | Path, fix_commit_shas: list[str]
) -> list[BlameResult]:
    repo = Repo(repo_path)
    return [_find_bug_introducing_commits(repo, sha) for sha in fix_commit_shas]


def _find_bug_introducing_commits(repo: Repo, fix_commit_sha: str) -> BlameResult:
    try:
        commit = repo.commit(fix_commit_sha)
    except (ValueError, BadName):
        return BlameResult(
            fix_commit_sha, (), skipped_reason="commit not found in local repository"
        )

    if len(commit.parents) != 1:
        return BlameResult(fix_commit_sha, (), skipped_reason="not a single-parent commit")

    parent = commit.parents[0]
    introducing_shas: set[str] = set()

    for file_path, start, end in _changed_old_line_ranges(repo, parent.hexsha, commit.hexsha):
        introducing_shas.update(_blame_range(repo, parent.hexsha, file_path, start, end))

    return BlameResult(fix_commit_sha, tuple(sorted(introducing_shas)))


def _changed_old_line_ranges(repo: Repo, parent_sha: str, commit_sha: str):
    diff_text = repo.git.diff(parent_sha, commit_sha, "-w", "--unified=0")
    old_file: str | None = None

    for line in diff_text.splitlines():
        if line.startswith("--- "):
            path = line[4:]
            old_file = None if path == "/dev/null" else path.removeprefix("a/")
        elif line.startswith("@@"):
            match = _HUNK_HEADER.match(line)
            if not match or old_file is None:
                continue
            old_start = int(match.group(1))
            old_count = int(match.group(2)) if match.group(2) is not None else 1
            if old_count == 0:
                continue
            yield old_file, old_start, old_start + old_count - 1


def _blame_range(repo: Repo, parent_sha: str, file_path: str, start: int, end: int) -> set[str]:
    output = repo.git.blame(
        "-w", "-L", f"{start},{end}", "--porcelain", parent_sha, "--", file_path
    )
    return {match.group(1) for line in output.splitlines() if (match := _BLAME_SHA.match(line))}
