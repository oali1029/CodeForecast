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
| Feature extraction | Implemented (per-commit features; history-aware features planned) |
| Defect labeling | Implemented and validated against real data |
| Model training | Implemented — 3 baselines compared, no clear winner yet |
| Risk prediction | Not started |
| Explanation | Not started |
| Test mapping & prioritization | Not started |
| Testing budget selection | Not started |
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
split and compared on the same metrics. Full results, methodology, and
interpretation are in [`docs/evaluation.md`](docs/evaluation.md); in
short:

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.114 | 0.746 | 0.198 | 0.675 | 0.175 |
| Random forest | 0.194 | 0.116 | 0.145 | 0.727 | 0.158 |
| Gradient boosting | 0.127 | 0.696 | 0.214 | 0.705 | 0.195 |

There is no clean winner. Random forest ranks best by ROC-AUC but its
default-threshold recall is too low to be useful in practice; gradient
boosting is the most balanced performer at the default threshold.
Classification threshold has not been tuned yet - that is an open next
step, not something assumed away.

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
