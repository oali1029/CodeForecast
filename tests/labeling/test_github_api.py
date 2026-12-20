from unittest.mock import Mock

import pytest

from codeforecast.labeling import github_api


def _page(nodes: list[dict], has_next_page: bool, end_cursor: str | None = None) -> dict:
    return {
        "data": {
            "search": {
                "pageInfo": {"hasNextPage": has_next_page, "endCursor": end_cursor},
                "nodes": nodes,
            }
        }
    }


def _issue_node(number: int, linked_prs: list[dict]) -> dict:
    return {"number": number, "closedByPullRequestsReferences": {"nodes": linked_prs}}


def _pr_ref(number: int, merged: bool = True, merge_sha: str | None = "sha") -> dict:
    return {
        "number": number,
        "merged": merged,
        "mergeCommit": {"oid": merge_sha} if merge_sha else None,
    }


def test_resolves_linked_merged_pull_request(monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page([_issue_node(1, [_pr_ref(10, merge_sha="sha1")])], has_next_page=False)
    monkeypatch.setattr(github_api, "_execute_graphql", lambda *args, **kwargs: page)

    results = github_api.fetch_bug_fix_merge_commits("owner", "repo", "token")

    assert results == [
        github_api.BugFixCommit(issue_number=1, pull_request_number=10, merge_commit_sha="sha1")
    ]


def test_skips_issue_with_no_linked_pull_request(monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page([_issue_node(2, [])], has_next_page=False)
    monkeypatch.setattr(github_api, "_execute_graphql", lambda *args, **kwargs: page)

    results = github_api.fetch_bug_fix_merge_commits("owner", "repo", "token")

    assert results == []


def test_skips_unmerged_pull_request(monkeypatch: pytest.MonkeyPatch) -> None:
    page = _page([_issue_node(3, [_pr_ref(30, merged=False)])], has_next_page=False)
    monkeypatch.setattr(github_api, "_execute_graphql", lambda *args, **kwargs: page)

    results = github_api.fetch_bug_fix_merge_commits("owner", "repo", "token")

    assert results == []


def test_follows_pagination_across_pages(monkeypatch: pytest.MonkeyPatch) -> None:
    page_one = _page(
        [_issue_node(1, [_pr_ref(10, merge_sha="sha1")])],
        has_next_page=True,
        end_cursor="cursor1",
    )
    page_two = _page([_issue_node(2, [_pr_ref(20, merge_sha="sha2")])], has_next_page=False)
    pages = [page_one, page_two]

    def fake_execute(token: str, query: str, variables: dict) -> dict:
        return pages.pop(0)

    monkeypatch.setattr(github_api, "_execute_graphql", fake_execute)

    results = github_api.fetch_bug_fix_merge_commits("owner", "repo", "token")

    assert [r.issue_number for r in results] == [1, 2]


def test_execute_graphql_raises_on_error_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    mock_response = Mock()
    mock_response.raise_for_status.return_value = None
    mock_response.json.return_value = {"errors": [{"message": "boom"}]}
    monkeypatch.setattr(github_api.requests, "post", lambda *args, **kwargs: mock_response)

    with pytest.raises(github_api.GitHubGraphQLError):
        github_api._execute_graphql("token", "query", {})
