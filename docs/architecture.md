# Architecture

This document describes the intended design of CodeForecast and its current
implementation status. It will be updated as the project develops; nothing
described here should be read as already built unless marked "Implemented."

## Problem

Given a software change (a commit or pull request), estimate how likely it
is to introduce a defect, explain why, and recommend which automated
regression tests to run first given a limited testing time budget.

## Pipeline

The system is organized as a sequence of stages. Each stage consumes the
output of the previous one and can be developed and tested independently.

1. **Repository data collection** — read commit history and metadata from a
   Git repository.
2. **Feature extraction** — derive change-level metrics from each commit
   (e.g. churn, files changed, file history).
3. **Defect labeling** — determine, for historical commits, whether a change
   is considered defect-introducing, using a documented methodology.
4. **Model training** — fit and compare interpretable baseline models on
   the labeled dataset.
5. **Risk prediction** — score new/unseen commits for defect probability
   and model confidence.
6. **Explanation** — surface which features drove a given prediction.
7. **Impact analysis** — identify which parts of the codebase a change
   affects.
8. **Test mapping** — associate changed components with relevant automated
   tests.
9. **Test prioritization** — rank the mapped tests by expected defect-detection
   value.
10. **Testing budget selection** — given a limited time budget, select the
    subset of prioritized tests expected to provide the most value.
11. **CI integration** — run risk analysis automatically on pull requests.

Stages 1–6 (defect risk prediction) are the current focus. Stages 7–11
(test prioritization) are future work and will not be started until the
defect risk model is working correctly.

**A known limitation of stage 5 as implemented:** predicting risk for one
commit requires resolving the repository's historical defect labels
(GitHub API calls plus blame-tracing) to correctly compute history-aware
features such as prior defect frequency, not just a local `git log`. This
makes a single prediction accurate but slow - unsuitable for interactive
or high-frequency use without a precomputed history store, which has not
been built.

**A known limitation of stage 6 as implemented:** explanation only
supports logistic regression, via an exact decomposition of its
coefficients (no approximation needed for a linear model). Random forest
and gradient boosting predictions cannot currently be explained; that
would require a different technique (e.g. SHAP or impurity-based feature
importances), which has not been justified yet given logistic regression
is the current production model.

**A known limitation of stage 8 as implemented:** test mapping is a
naming heuristic (shared path/filename tokens between a changed file and
a test file), not semantic or coverage-based analysis - no import graph
or coverage instrumentation is used. Validated against the real
`scrapy/scrapy` test suite: it correctly surfaces the right test file as
the top match for most changed files, but has two documented weak spots.
`__init__.py` files carry almost no distinguishing tokens beyond their
package name, so they match weakly or not at all. Tied scores are broken
alphabetically, which does not always surface the best match first (e.g.
`scrapy/core/scheduler.py` ties with two unrelated `test_core_*` files
and loses alphabetically to them, rather than ranking the correct
`test_scheduler.py` first). Tokenizing only splits on path separators
and underscores, not concatenated compound words: `scrapy/statscollectors.py`
does not match `tests/test_stats.py` at all, because "statscollectors" is
one token with no separator to split on. This was not "fixed" with
compound-word splitting (e.g. camelCase-style heuristics), since that
risks introducing new false positives for a heuristic that is already
approximate - it is recorded as a known gap instead. Stage 7 (impact
analysis via import/module dependency graphs, which would catch
indirectly-affected code that naming alone cannot) remains unimplemented
and would need to precede a more accurate version of this stage.

**Stage 9 (test prioritization)** ranks a commit's mapped tests by
relevance to the change - the sum of their stage-8 mapping scores across
every changed file they matched - and is therefore subject to every
stage-8 limitation above. It deliberately does not multiply this by the
commit's own defect-risk probability from stage 5: that probability
answers "how likely is this change defective" (one number for the whole
commit), while prioritization answers "given I am testing this change at
all, which of its tests matters most" - a different question that
multiplying the two together would distort (every test in a low-risk
commit would look artificially unimportant, and vice versa). A test's
HIGH/MEDIUM/LOW label is relative to the top-scoring test in that
specific commit's own list; it is not a calibrated probability and is not
comparable across different commits' test lists.

**Stage 10 (testing budget selection)** selects a subset of the
prioritized tests that fits within a time budget, using the standard
greedy knapsack approximation: take tests in order of value per minute
(priority score / duration), skipping any test that would overflow the
remaining budget and continuing to check the rest, rather than stopping
at the first one that does not fit. This is not a guaranteed-optimal
selection (an exact solution needs dynamic programming over discretized
durations) - the greedy approximation was chosen for the same reason
every model in this project started simple: it is easy to explain and
reason about.

**A known limitation of stage 10 as implemented:** there is no real
per-test execution-time data anywhere in this project - nothing has
instrumented or recorded how long tests actually take to run. Durations
must be supplied by the caller. Tests with no known duration are excluded
from selection rather than assigned a guessed default, and are reported
separately so that gap stays visible. Wiring in real duration data (e.g.
from a `pytest --durations` run) has not been done and would be the
natural next step before this stage is useful end to end.

## Planned module layout

```
src/codeforecast/
    collection/      # stage 1 — repository/commit data collection
    features/        # stage 2 — change feature extraction
    labeling/         # stage 3 — defect labeling methodology
    models/           # stage 4-5 — training and inference
    explain/          # stage 6 — prediction explanation
    testmapping/      # stage 7-8 — change-to-test mapping
    prioritize/       # stage 9-10 — risk-based test prioritization and budget
    api/              # FastAPI service exposing predictions
```

Modules are added as their corresponding stage is implemented, not in
advance.

## Technology choices

- **Python** as the implementation language throughout.
- **pandas / NumPy** for data manipulation.
- **scikit-learn** for baseline models (logistic regression, random forest,
  gradient boosting); additional libraries (e.g. XGBoost) are added only if
  they demonstrate a clear benefit over the baselines.
- **FastAPI** to expose risk prediction as a service, once prediction works
  end to end offline.
- **pytest** for testing.
- **Docker** for reproducible environments, introduced once there is a
  service worth containerizing.

Infrastructure (databases, experiment tracking, CI) is added only when a
concrete need for it appears in the project, not preemptively.

## Data and labeling

Only public, open-source repositories and datasets are used. Defect labels
are not assumed from commit-adjacency to a bug fix; the labeling
methodology is documented separately once implemented, including its
known limitations.

## Status

| Stage | Status |
|---|---|
| Repository data collection | Implemented |
| Feature extraction | Implemented (per-commit and history-aware features) |
| Defect labeling | Implemented and validated against real data ([labeling-methodology.md](labeling-methodology.md)) |
| Model training | Implemented — 3 baselines compared, threshold tuned, history-aware features evaluated ([evaluation.md](evaluation.md)) |
| Risk prediction | Implemented — single-commit inference from a persisted model; not yet latency-optimized |
| Explanation | Implemented — logistic regression only, via exact coefficient decomposition |
| Impact analysis | Planned |
| Test mapping | Implemented — naming-token overlap heuristic, validated against real scrapy test layout |
| Test prioritization | Implemented — ranks mapped tests by relevance, kept separate from commit-level risk |
| Testing budget selection | Implemented — greedy knapsack approximation; needs real per-test duration data to be useful end to end |
| CI integration | Planned |
