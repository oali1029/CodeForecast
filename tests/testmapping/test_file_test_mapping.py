from codeforecast.testmapping.file_test_mapping import (
    map_changed_file_to_tests,
    map_changed_files_to_tests,
)

# These candidate lists and expected top matches are drawn from the real
# scrapy/scrapy repository, verified by inspecting its tests/ directory.
_SCRAPY_TEST_FILES = [
    "tests/test_core_downloader.py",
    "tests/test_downloader.py",
    "tests/test_downloadermiddleware.py",
    "tests/test_downloader_handlers.py",
    "tests/test_downloader_handler_twisted_http11.py",
    "tests/test_downloader_handler_twisted_http2.py",
    "tests/test_spidermiddleware.py",
    "tests/test_spidermiddleware_depth.py",
    "tests/test_spidermiddleware_referer.py",
    "tests/test_commands.py",
    "tests/test_command_fetch.py",
]


def test_handles_injected_token_and_plural_mismatch() -> None:
    matches = map_changed_file_to_tests(
        "scrapy/core/downloader/handlers/http11.py", _SCRAPY_TEST_FILES
    )

    assert matches[0].test_file == "tests/test_downloader_handler_twisted_http11.py"


def test_handles_plural_to_singular_mismatch() -> None:
    matches = map_changed_file_to_tests("scrapy/spidermiddlewares/depth.py", _SCRAPY_TEST_FILES)

    assert matches[0].test_file == "tests/test_spidermiddleware_depth.py"


def test_more_specific_test_file_outranks_a_generic_one() -> None:
    matches = map_changed_file_to_tests("scrapy/commands/fetch.py", _SCRAPY_TEST_FILES)

    assert matches[0].test_file == "tests/test_command_fetch.py"
    assert matches[1].test_file == "tests/test_commands.py"
    assert matches[0].score > matches[1].score


def test_unrelated_file_scores_no_matches() -> None:
    matches = map_changed_file_to_tests(
        "scrapy/commands/fetch.py", ["tests/test_spidermiddleware_depth.py"]
    )

    assert matches == []


def test_matches_ranked_by_shared_token_count() -> None:
    matches = map_changed_file_to_tests(
        "scrapy/core/downloader/handlers/http11.py", _SCRAPY_TEST_FILES
    )

    scores = [match.score for match in matches]
    assert scores == sorted(scores, reverse=True)


def test_map_changed_files_to_tests_covers_each_input() -> None:
    results = map_changed_files_to_tests(
        ["scrapy/spidermiddlewares/depth.py", "scrapy/commands/fetch.py"],
        ["tests/test_spidermiddleware_depth.py"],
    )

    assert set(results) == {"scrapy/spidermiddlewares/depth.py", "scrapy/commands/fetch.py"}
    assert results["scrapy/spidermiddlewares/depth.py"][0].test_file == (
        "tests/test_spidermiddleware_depth.py"
    )
    assert results["scrapy/commands/fetch.py"] == []
