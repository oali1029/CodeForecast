"""Resolves bug-labeled closed issues to the merge commit that fixed them.

GitHub's REST API does not expose which pull request closed an issue.
GraphQL's `closedByPullRequestsReferences` field does, and it lets the
search, the issue-to-PR linkage, and the merge commit SHA all be resolved
in one paginated query. See docs/labeling-methodology.md for how this
fits into the overall labeling pipeline, including why some issues are
expected to resolve to nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import requests

GITHUB_GRAPHQL_URL = "https://api.github.com/graphql"

_SEARCH_QUERY = """
query($searchQuery: String!, $after: String) {
  search(query: $searchQuery, type: ISSUE, first: 50, after: $after) {
    pageInfo {
      hasNextPage
      endCursor
    }
    nodes {
      ... on Issue {
        number
        closedByPullRequestsReferences(first: 5) {
          nodes {
            number
            merged
            mergeCommit {
              oid
            }
          }
        }
      }
    }
  }
}
"""


class GitHubGraphQLError(RuntimeError):
    """Raised when the GitHub GraphQL API returns an errors payload."""


@dataclass(frozen=True)
class BugFixCommit:
    issue_number: int
    pull_request_number: int
    merge_commit_sha: str


def fetch_bug_fix_merge_commits(owner: str, repo: str, token: str) -> list[BugFixCommit]:
    """Returns one BugFixCommit per merged pull request that closed a bug-labeled issue.

    Issues with no linked pull request, or whose linked pull request was
    never merged, are skipped. This is expected attrition, not an error.
    """
    search_query = f"repo:{owner}/{repo} label:bug is:issue is:closed"
    results: list[BugFixCommit] = []
    cursor: str | None = None

    while True:
        variables = {"searchQuery": search_query, "after": cursor}
        page = _execute_graphql(token, _SEARCH_QUERY, variables)
        search = page["data"]["search"]
        for issue_node in search["nodes"]:
            results.extend(_resolve_issue(issue_node))

        page_info = search["pageInfo"]
        if not page_info["hasNextPage"]:
            break
        cursor = page_info["endCursor"]

    return results


def _resolve_issue(issue_node: dict) -> list[BugFixCommit]:
    issue_number = issue_node["number"]
    linked_prs = issue_node["closedByPullRequestsReferences"]["nodes"]
    return [
        BugFixCommit(
            issue_number=issue_number,
            pull_request_number=pr["number"],
            merge_commit_sha=pr["mergeCommit"]["oid"],
        )
        for pr in linked_prs
        if pr["merged"] and pr["mergeCommit"] is not None
    ]


def _execute_graphql(token: str, query: str, variables: dict) -> dict:
    response = requests.post(
        GITHUB_GRAPHQL_URL,
        json={"query": query, "variables": variables},
        headers={"Authorization": f"bearer {token}"},
        timeout=30,
    )
    response.raise_for_status()
    payload = response.json()
    if "errors" in payload:
        raise GitHubGraphQLError(payload["errors"])
    return payload
