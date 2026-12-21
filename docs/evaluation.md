# Baseline Model Evaluation

## Methodology

**Split.** The train/test split is chronological (oldest commits in train,
newest in test), not a random shuffle. Defect risk prediction has to
simulate predicting a future commit's risk from past commits; a random
split would let information from later commits leak into training, which
does not match how the system would actually be used. See
`chronological_train_test_split` in `src/codeforecast/models/train.py`.

**Metrics.** The defective class is a small minority (see
`docs/labeling-methodology.md`), so accuracy alone would be misleading - a
model that always predicts "clean" would still score over 90% accuracy
while being useless. Evaluation instead reports precision, recall, F1,
ROC-AUC, PR-AUC, and the confusion matrix. PR-AUC is read relative to the
test set's own base rate, not in isolation, since PR-AUC has no fixed
"good" threshold the way ROC-AUC's 0.5 baseline does.

**Reproducing these numbers.** `scripts/train_baseline.py <repo_path>
<owner> <repo_name>` runs the full pipeline (collection, feature
extraction, labeling, chronological split, training, evaluation) against
a local clone and prints the same numbers reported below. A full run
against `scrapy/scrapy` takes roughly 15-20 minutes, dominated by GitHub
API calls and `git blame` subprocess overhead.

## Results: Logistic Regression Baseline

Measured against a full local clone of `scrapy/scrapy`
(11,792 commits).

| | Rows | Positive | Positive rate |
|---|---|---|---|
| Total labeled dataset | 11,407 | 469 | 4.1% |
| Train | 9,125 | 288 | 3.2% |
| Test | 2,282 | 181 | 7.9% |

| Metric | Value |
|---|---|
| Precision | 0.114 |
| Recall | 0.746 |
| F1 | 0.198 |
| ROC-AUC | 0.675 |
| PR-AUC | 0.175 |

Confusion matrix (test set):

| | Predicted clean | Predicted defective |
|---|---|---|
| **Actual clean** | 1051 (TN) | 1050 (FP) |
| **Actual defective** | 46 (FN) | 135 (TP) |

## Interpretation

**There is real signal.** ROC-AUC of 0.675 is meaningfully above the 0.5
random baseline. PR-AUC of 0.175 is about 2.2x the test set's own base
rate (0.079) - the relevant comparison for PR-AUC, since the metric is
sensitive to class balance and 0.175 would mean something different at a
different base rate.

**Precision is weak in absolute terms.** `class_weight="balanced"`
pushes the decision boundary toward recall under severe imbalance: the
model predicts "defective" for 1,185 of 2,282 test commits (52%) to
catch 135 of 181 actual defective ones (74.6% recall). As-is, this is not
precise enough to usefully prioritize tests - flagging half of all
commits as risky does not meaningfully narrow anything down.

**This is an expected result for a first baseline, not a failure.** The
feature set is deliberately small and per-commit only (lines
added/deleted, churn, files changed, message length, test-file-touched).
It has no history-aware signal (file age, prior defect frequency,
contributor count) and no code-complexity signal. The next steps are to
compare additional model families on the same split and metrics, and
only then decide whether richer features or a different modeling
approach are worth the added complexity.
