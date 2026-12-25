"""Prioritizes a commit's mapped candidate tests by relevance to the change.

This deliberately does not multiply a test's priority by the commit's own
defect-risk probability (codeforecast.models.predict). That probability
answers "how likely is this change defective" - one number for the whole
commit. This answers a different question: "given I am testing this
change at all, which of its mapped tests matters most." Multiplying the
two together would make every test in a low-risk commit look artificially
unimportant relative to a high-risk one, which is not the question being
asked here - the two are reported separately.

A test's risk_label is relative to the highest-scoring test in this
commit's own list, not a calibrated probability - it is not comparable
across different commits' test lists the way predict_commit_risk's
output is.
"""

from __future__ import annotations

from dataclasses import dataclass

from codeforecast.testmapping import map_changed_files_to_tests

_HIGH_THRESHOLD = 0.66
_MEDIUM_THRESHOLD = 0.33


@dataclass(frozen=True)
class TestPriority:
    test_file: str
    priority_score: int
    risk_label: str
    matched_files: tuple[str, ...]


def _risk_label(score: int, max_score: int) -> str:
    ratio = score / max_score
    if ratio >= _HIGH_THRESHOLD:
        return "HIGH"
    if ratio >= _MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"


def prioritize_tests(changed_files: list[str], test_files: list[str]) -> list[TestPriority]:
    mapping = map_changed_files_to_tests(changed_files, test_files)

    aggregated_scores: dict[str, int] = {}
    matched_files: dict[str, list[str]] = {}
    for changed_file, matches in mapping.items():
        for match in matches:
            aggregated_scores[match.test_file] = (
                aggregated_scores.get(match.test_file, 0) + match.score
            )
            matched_files.setdefault(match.test_file, []).append(changed_file)

    if not aggregated_scores:
        return []

    max_score = max(aggregated_scores.values())
    priorities = [
        TestPriority(
            test_file=test_file,
            priority_score=score,
            risk_label=_risk_label(score, max_score),
            matched_files=tuple(matched_files[test_file]),
        )
        for test_file, score in aggregated_scores.items()
    ]

    return sorted(priorities, key=lambda item: (-item.priority_score, item.test_file))
