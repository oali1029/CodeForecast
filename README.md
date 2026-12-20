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
| Model training | Not started |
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
doc anticipated. No model has been trained on this dataset yet; that is
the next stage of the project.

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
