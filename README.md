# CodeForecast

Machine learning for defect risk prediction and regression test prioritization.

## Problem

Most regression testing treats every code change the same way: run the
full suite, or fall back to intuition about what "probably needs
testing." CodeForecast asks a narrower, more useful question instead:
given a specific software change, how likely is it to introduce a
defect, and which automated tests would catch that defect fastest?

The long-term goal is a system that can answer: *given this change and
the testing time actually available, what should be run first?*

## Status

This project is under active, incremental development. Current state:

| Stage | Status |
|---|---|
| Repository data collection | Implemented |
| Feature extraction | Implemented (per-commit and history-aware features) |
| Defect labeling | Implemented and validated against real data |
| Model training | Implemented — 3 baselines compared, no clear winner yet |
| Risk prediction | Implemented — single-commit inference from a persisted model |
| Explanation | Implemented — logistic regression only, via exact coefficient decomposition |
| Test mapping | Implemented — naming-token overlap heuristic |
| Test prioritization | Implemented — ranks mapped tests by relevance, kept separate from commit-level risk |
| Testing budget selection | Implemented — greedy knapsack approximation; needs real per-test duration data to be useful end to end |
| CI integration | Not started |

See [`docs/architecture.md`](docs/architecture.md) for the full pipeline
design and [`docs/labeling-methodology.md`](docs/labeling-methodology.md)
for the defect labeling approach and its documented limitations.

## Target dataset

CodeForecast's labeling pipeline is implemented and has been run against
real history from [`scrapy/scrapy`](https://github.com/scrapy/scrapy),
chosen after comparing several candidate repositories on the size of
their labeled-bug pool (see the methodology doc for the comparison).

A full run over all 11,792 commits in that repository's history produced:

- 218 bug-fixing commits resolved via the GitHub API
- 469 bug-introducing commits identified via blame-tracing
- 198 commits excluded as fix commits themselves, 183 as automated/bot
  commits, 4 as right-censored (too recent to have a known fix)
- **Final labeled dataset: 11,407 commits — 469 defect-introducing (1),
  10,938 clean (0)**, a positive rate of about 4.1%

This confirms, on real data, the severe class imbalance the methodology
doc anticipated.

## Baseline model results

Three baseline models (logistic regression, random forest, gradient
boosting) were trained on this dataset with a chronological train/test
split, a tuned classification threshold per model, and - in the most
recent iteration - four added history-aware features (file age, prior
modification count, prior contributor count, prior defect frequency).
Full results, methodology, and interpretation are in
[`docs/evaluation.md`](docs/evaluation.md); in short:

| Model (tuned threshold) | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.133 | 0.829 | 0.230 | 0.744 | 0.156 |
| Random forest | 0.177 | 0.276 | 0.216 | 0.700 | 0.171 |
| Gradient boosting | 0.117 | 0.580 | 0.194 | 0.672 | 0.129 |

There is still no clean winner, and the added history-aware features did
not clearly improve on the prior (per-commit-only) baselines - the
project's best-ever F1 (gradient boosting, 0.244, per-commit features
only) was not beaten after adding them. This is documented honestly as a
mixed/negative result in `docs/evaluation.md` rather than reframed as a
win.

## Risk prediction

A trained model (logistic regression, the best current result for the
history-aware feature set) can be persisted and used to score a single,
already-committed commit:

```bash
python scripts/train_production_model.py <repo_path> <owner> <repo_name>
python scripts/predict_risk.py <repo_path> <owner> <repo_name> <commit_hash>
```

This is accurate but not low-latency: computing history-aware features
correctly requires resolving the repository's defect labels (GitHub API
calls plus blame-tracing), not just a local `git log`. See the known
limitation noted in `docs/architecture.md`.

`scripts/predict_risk.py` also prints the primary risk factors behind
the prediction - each feature's exact contribution to the predicted
log-odds, ranked by magnitude. This only works for logistic regression;
random forest and gradient boosting predictions cannot currently be
explained (see `docs/architecture.md`).

## Test mapping

Changed files can be mapped to candidate automated tests by comparing
path/filename tokens (e.g. `scrapy/spidermiddlewares/depth.py` matches
`tests/test_spidermiddleware_depth.py`), since real repositories name
test files after the module they cover without a clean 1:1 path mirror:

```python
from codeforecast.testmapping import map_changed_file_to_tests

map_changed_file_to_tests("scrapy/commands/fetch.py", test_files)
# -> tests/test_command_fetch.py ranks above tests/test_commands.py
```

Validated against the real `scrapy/scrapy` test suite. This is a naming
heuristic, not semantic or coverage-based analysis, with documented weak
spots (`__init__.py` files, alphabetic tie-breaking, concatenated
compound words like `statscollectors`) - see `docs/architecture.md`.

## Test prioritization

Given a commit's changed files, its mapped tests can be ranked by
relevance - the sum of each test's mapping score across every changed
file it matched:

```python
from codeforecast.prioritize import prioritize_tests

prioritize_tests(changed_files, test_files)
# -> [TestPriority(test_file=..., priority_score=4, risk_label="HIGH", ...), ...]
```

This is deliberately *not* multiplied by the commit's own defect-risk
probability - that answers "how likely is this change defective" as one
number for the whole commit, while this answers "which of its tests
matters most," a different question. A test's `risk_label` is relative
to the top-scoring test in that commit's own list, not a calibrated,
cross-commit-comparable probability. See `docs/architecture.md`.

## Testing budget selection

Given prioritized tests and a time budget, select the subset expected to
provide the most value per minute, using the standard greedy knapsack
approximation (not a guaranteed-optimal solve):

```python
from codeforecast.prioritize import select_tests_within_budget

select_tests_within_budget(priorities, durations, budget=20)
# -> BudgetSelection(selected=(...), skipped=(...), missing_duration=(...), ...)
```

**This needs real per-test duration data to be useful, and that does not
exist in this project yet** - nothing has measured or recorded how long
tests actually take to run. `durations` must be supplied by the caller;
tests with no known duration are excluded from selection and reported
separately rather than assigned a guessed default. See
`docs/architecture.md`.

## Setup

Requires Python 3.11+.

```bash
python -m venv .venv
.venv\Scripts\activate       # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -e ".[dev]"
```

The labeling pipeline calls the GitHub API and needs a personal access
token (read-only access to public repositories is sufficient):

```bash
cp .env.example .env
# then set GITHUB_TOKEN=<your token> in .env
```

Run the test suite:

```bash
pytest
ruff check .
```

## Project layout

See [`docs/architecture.md`](docs/architecture.md) for the full planned
module layout and technology rationale.
