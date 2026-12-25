import pytest

from codeforecast.prioritize.budget import select_tests_within_budget
from codeforecast.prioritize.test_priority import TestPriority as _TestPriority


def _priority(test_file: str, score: int) -> _TestPriority:
    return _TestPriority(
        test_file=test_file, priority_score=score, risk_label="HIGH", matched_files=()
    )


def test_select_tests_within_budget_skips_and_continues() -> None:
    # Density: B=3.0 (6/2), A=2.0 (10/5), C=1.0 (4/4). Greedy order is B, A, C.
    # A doesn't fit after B (remaining=4, duration=5), but C still fits
    # afterward (remaining=4, duration=4) - this is the skip-and-continue
    # behavior, not stopping at the first test that doesn't fit.
    a = _priority("test_a.py", score=10)
    b = _priority("test_b.py", score=6)
    c = _priority("test_c.py", score=4)
    durations = {"test_a.py": 5, "test_b.py": 2, "test_c.py": 4}

    result = select_tests_within_budget([a, b, c], durations, budget=6)

    assert [p.test_file for p in result.selected] == ["test_b.py", "test_c.py"]
    assert result.skipped == (a,)
    assert result.total_duration == 6
    assert result.budget == 6


def test_select_tests_within_budget_prefers_higher_density_first() -> None:
    cheap_valuable = _priority("test_cheap.py", score=10)
    expensive_less_valuable = _priority("test_expensive.py", score=5)
    durations = {"test_cheap.py": 1, "test_expensive.py": 10}

    result = select_tests_within_budget(
        [expensive_less_valuable, cheap_valuable], durations, budget=1
    )

    assert [p.test_file for p in result.selected] == ["test_cheap.py"]
    assert result.skipped == (expensive_less_valuable,)


def test_select_tests_within_budget_excludes_tests_with_unknown_duration() -> None:
    known = _priority("test_known.py", score=5)
    unknown = _priority("test_unknown.py", score=100)

    result = select_tests_within_budget([known, unknown], {"test_known.py": 1}, budget=10)

    assert result.missing_duration == (unknown,)
    assert unknown not in result.selected
    assert unknown not in result.skipped


def test_select_tests_within_budget_rejects_non_positive_duration() -> None:
    priority = _priority("test_zero.py", score=5)

    with pytest.raises(ValueError, match="must be positive"):
        select_tests_within_budget([priority], {"test_zero.py": 0}, budget=10)


def test_select_tests_within_budget_handles_empty_input() -> None:
    result = select_tests_within_budget([], {}, budget=10)

    assert result.selected == ()
    assert result.skipped == ()
    assert result.missing_duration == ()
    assert result.total_duration == 0
