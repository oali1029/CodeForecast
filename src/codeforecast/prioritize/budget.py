"""Selects which tests to run within a limited time budget.

This is the classic 0/1 knapsack problem: maximize total priority score
subject to a total-duration constraint. An exact solution requires
dynamic programming over discretized durations; this instead uses the
standard greedy approximation - take tests in order of value per minute
(priority_score / duration), skipping any that would overflow the
remaining budget and continuing to the next. It is not guaranteed to find
the optimal subset, but it is simple, fast, and easy to explain, which
matches every other model choice in this project.

There is no actual per-test execution-time data anywhere in this project
- nothing has instrumented or recorded how long tests take to run.
Durations must be supplied by the caller (e.g. from a real
`pytest --durations` run, which is not yet wired in). A test with no
known duration cannot be scheduled against a budget responsibly, so it is
excluded from selection and reported separately rather than guessed at.
"""

from __future__ import annotations

from dataclasses import dataclass

from codeforecast.prioritize.test_priority import TestPriority


@dataclass(frozen=True)
class BudgetSelection:
    selected: tuple[TestPriority, ...]
    skipped: tuple[TestPriority, ...]
    missing_duration: tuple[TestPriority, ...]
    total_duration: float
    budget: float


def select_tests_within_budget(
    priorities: list[TestPriority], durations: dict[str, float], budget: float
) -> BudgetSelection:
    known = [p for p in priorities if p.test_file in durations]
    missing = [p for p in priorities if p.test_file not in durations]

    for priority in known:
        if durations[priority.test_file] <= 0:
            raise ValueError(f"duration for {priority.test_file} must be positive")

    ranked = sorted(
        known,
        key=lambda p: (
            -(p.priority_score / durations[p.test_file]),
            -p.priority_score,
            p.test_file,
        ),
    )

    selected = []
    skipped = []
    remaining = budget
    for priority in ranked:
        duration = durations[priority.test_file]
        if duration <= remaining:
            selected.append(priority)
            remaining -= duration
        else:
            skipped.append(priority)

    return BudgetSelection(
        selected=tuple(selected),
        skipped=tuple(skipped),
        missing_duration=tuple(missing),
        total_duration=budget - remaining,
        budget=budget,
    )
