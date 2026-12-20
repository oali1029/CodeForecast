# Defect Labeling Methodology

This document specifies how historical commits in the target repository are
labeled as defect-introducing or clean. It is written before the labeling
pipeline is implemented so the implementation can be checked against it.
Limitations are documented here deliberately rather than discovered later.

## Target repository

**`scrapy/scrapy`**, chosen after comparing it against several candidates
(`psf/requests`, `pallets/flask`, `pallets/click`, `psf/black`,
`pylint-dev/pylint`) on three criteria: size of the labeled-bug pool, total
commit history to mine, and presence of a real pytest suite (needed later
for test prioritization).

| Repo | Closed issues labeled `bug` | Commits | Notes |
|---|---|---|---|
| `scrapy/scrapy` | **400** | ~11,800 | Chosen. 178 pytest test files. |
| `psf/requests` | 122 | ~6,500 | Smaller labeled pool. |
| `pallets/click` | 53 | — | Smaller labeled pool. |
| `pallets/flask` | 36 | — | Smaller labeled pool. |
| `psf/black` | 0 | — | No `bug` label in use. |
| `pylint-dev/pylint` | 0 | — | No `bug` label in use (as queried). |

Counts were pulled directly from the GitHub Search API
(`label:bug is:issue is:closed`), not estimated.

## Why commit messages alone are not sufficient

`scrapy` (like `requests`) merges pull requests with squash-merge, so a
commit's message is just `"<PR title> (#NNNN)"` — the actual issue linkage
("Fixes #123") lives in the **pull request description**, not the commit
message. Searching commit messages for fix/close keywords finds only ~2% of
commits. The labeling pipeline must therefore query the **GitHub REST API**
for issues and their linked/closing pull requests, in addition to mining
local git history for commit metadata.

## Method

This is a scoped, simplified variant of SZZ (Śliwerski, Zimmermann, Zeller,
2005), not the full algorithm or its refined variants (AG-SZZ, RA-SZZ,
MA-SZZ). The steps:

1. **Identify bug-fixing commits.** Query the GitHub API for issues with
   `label:bug` and `state:closed`. For each, find the pull request that
   closed it and resolve that PR to its merge commit SHA on the default
   branch.
2. **Exclude non-code noise.** Drop bug-fixing commits that are
   merge/dependency-bump/bot-authored commits, or that touch no source
   files.
3. **Trace bug-introducing commits.** For each bug-fixing commit, diff it
   against its parent to find the lines it modified or deleted. Use `git
   blame` (ignoring whitespace-only changes) to find which earlier commit
   last touched each of those lines. Those earlier commits are the
   candidate bug-introducing commits for this fix. A single fix can
   implicate more than one bug-introducing commit; all are kept.
4. **Assign labels.** Commits identified as bug-introducing are labeled
   defective (`1`). Commits not implicated by any resolved fix are labeled
   clean (`0`) — **except** for a right-censoring window: commits close
   enough to the end of the collected history that a fix would not have had
   time to appear yet are excluded entirely rather than labeled clean.
5. **Exclude automated commits from both classes.** Dependabot/CI-bump
   commits are not human code changes and are dropped from the dataset
   rather than counted as either clean or defective.

## Known limitations

These are inherent to this approach and this repository, and are stated
here rather than discovered in the results section later:

- **Label completeness depends on `scrapy`'s own issue discipline.** Bugs
  that were never reported, never labeled `bug`, or fixed without
  referencing an issue are invisible to this method. This means some
  commits labeled "clean" may in fact be defective — the clean label means
  "no known fix found," not "verified correct."
- **Blame-tracing noise.** A fix's diff can include lines touched by
  unrelated refactors or formatting changes, which would be incorrectly
  implicated as bug-introducing. Refactor-aware filtering (as in RA-SZZ) is
  out of scope for v1; this is a known source of false positives in the
  defective class.
- **Right-censoring shrinks the usable dataset.** Recent commits are
  excluded rather than labeled, further reducing an already small labeled
  pool.
- **Small, imbalanced dataset.** The defective class is bounded above by
  400 bug-labeled issues and will be smaller in practice after commits that
  can't be cleanly resolved (ambiguous PR linkage, bug introduced in newly
  added code with no prior line to blame) are dropped. Class imbalance must
  be handled explicitly during model evaluation, not treated as a detail.
- **GitHub API rate limits bound pipeline runs.** Results are cached
  locally after collection so the full pipeline does not need to be re-run
  against the API repeatedly.
- **A merge commit SHA from the GitHub API can be unreachable locally.**
  Observed in practice on `scrapy`: `mergeCommit.oid` sometimes points to a
  commit missing from a full local clone (consistent with a history
  rewrite on the remote after the PR merged). These fix commits are
  skipped rather than causing a failure, which is further attrition beyond
  what the issue-to-PR resolution step already accounts for.

## Data sources

- Local git history (via the existing `collection` module) for full commit
  metadata.
- GitHub REST API, authenticated via a personal access token read from the
  environment, for: closed issues labeled `bug`, their linked/closing pull
  requests, and each PR's merge commit SHA.
