from codeforecast.prioritize.test_priority import prioritize_tests

_CHANGED_FILES = [
    "pkg/engine.py",
    "pkg/scheduler.py",
    "pkg/downloader.py",
    "pkg/pipeline.py",
]

# Designed so aggregated scores land at 4, 2, and 1 (max 4), giving clean
# HIGH/MEDIUM/LOW ratios of 1.0, 0.5, and 0.25 with no boundary ambiguity.
_TEST_FILES = [
    "tests/test_engine_scheduler_downloader_pipeline.py",
    "tests/test_engine_scheduler.py",
    "tests/test_engine.py",
    "tests/test_unrelated.py",
]


def test_prioritize_tests_ranks_by_aggregated_score_descending() -> None:
    priorities = prioritize_tests(_CHANGED_FILES, _TEST_FILES)

    assert [p.test_file for p in priorities] == [
        "tests/test_engine_scheduler_downloader_pipeline.py",
        "tests/test_engine_scheduler.py",
        "tests/test_engine.py",
    ]


def test_prioritize_tests_sums_scores_across_matched_files() -> None:
    priorities = prioritize_tests(_CHANGED_FILES, _TEST_FILES)
    by_file = {p.test_file: p for p in priorities}

    assert by_file["tests/test_engine_scheduler_downloader_pipeline.py"].priority_score == 4
    assert by_file["tests/test_engine_scheduler.py"].priority_score == 2
    assert by_file["tests/test_engine.py"].priority_score == 1


def test_prioritize_tests_assigns_labels_relative_to_top_score() -> None:
    priorities = prioritize_tests(_CHANGED_FILES, _TEST_FILES)
    by_file = {p.test_file: p for p in priorities}

    assert by_file["tests/test_engine_scheduler_downloader_pipeline.py"].risk_label == "HIGH"
    assert by_file["tests/test_engine_scheduler.py"].risk_label == "MEDIUM"
    assert by_file["tests/test_engine.py"].risk_label == "LOW"


def test_prioritize_tests_records_which_changed_files_matched() -> None:
    priorities = prioritize_tests(_CHANGED_FILES, _TEST_FILES)
    by_file = {p.test_file: p for p in priorities}

    assert set(by_file["tests/test_engine_scheduler_downloader_pipeline.py"].matched_files) == {
        "pkg/engine.py",
        "pkg/scheduler.py",
        "pkg/downloader.py",
        "pkg/pipeline.py",
    }
    assert set(by_file["tests/test_engine.py"].matched_files) == {"pkg/engine.py"}


def test_prioritize_tests_excludes_unmatched_test_files() -> None:
    priorities = prioritize_tests(_CHANGED_FILES, _TEST_FILES)

    assert "tests/test_unrelated.py" not in {p.test_file for p in priorities}


def test_prioritize_tests_returns_empty_list_when_nothing_matches() -> None:
    priorities = prioritize_tests(["pkg/zzz.py"], ["tests/test_unrelated.py"])

    assert priorities == []
