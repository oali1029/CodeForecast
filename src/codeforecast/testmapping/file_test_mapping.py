"""Maps changed source files to candidate automated tests by name.

There is no reliable, generic way to know which tests exercise a given
file without either running the suite with coverage instrumentation (not
available for arbitrary historical commits) or building a full import
dependency graph (a separate, larger problem - see the "impact analysis"
limitation in docs/architecture.md). This instead compares path tokens:
real repositories name test files after the module they cover, but not
with a clean 1:1 path mirror - e.g. scrapy/core/downloader/handlers/
http11.py is covered by tests/test_downloader_handler_twisted_http11.py,
which adds a token ("twisted") and singularizes "handlers". Matching on
shared tokens rather than exact path equality tolerates that.

This is a naming heuristic, not semantic analysis. It will miss a
genuinely related test with an unrelated name, and can score a
coincidental token overlap between two unrelated files. Both are
documented limitations, not edge cases this claims to solve.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_SPLIT_PATTERN = re.compile(r"[/_]")
_IGNORED_TOKENS = {"test", "tests", "init"}


def _singularize(token: str) -> str:
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


def _tokenize(path: str) -> set[str]:
    parts = Path(path).with_suffix("").parts
    if len(parts) > 1:
        # The top-level directory (the package name) is shared by every file
        # in the repo, so it carries no discriminating signal.
        parts = parts[1:]

    stem = "/".join(parts)
    tokens = (token.lower() for token in _SPLIT_PATTERN.split(stem) if token)
    return {_singularize(token) for token in tokens if token not in _IGNORED_TOKENS}


@dataclass(frozen=True)
class TestMatch:
    test_file: str
    shared_tokens: frozenset[str]

    @property
    def score(self) -> int:
        return len(self.shared_tokens)


def map_changed_file_to_tests(changed_file: str, test_files: list[str]) -> list[TestMatch]:
    changed_tokens = _tokenize(changed_file)
    if not changed_tokens:
        return []

    matches = []
    for test_file in test_files:
        shared = changed_tokens & _tokenize(test_file)
        if shared:
            matches.append(TestMatch(test_file=test_file, shared_tokens=frozenset(shared)))

    return sorted(matches, key=lambda match: (-match.score, match.test_file))


def map_changed_files_to_tests(
    changed_files: list[str], test_files: list[str]
) -> dict[str, list[TestMatch]]:
    return {
        changed_file: map_changed_file_to_tests(changed_file, test_files)
        for changed_file in changed_files
    }
