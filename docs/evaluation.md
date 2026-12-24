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
contributor count) and no code-complexity signal.

## Model Comparison

Random forest and gradient boosting were trained on the same
chronological split and the same six features, with class imbalance
handled the way each model actually supports it: `class_weight="balanced"`
for logistic regression and random forest, and an explicit
`sample_weight` from `compute_sample_weight("balanced", ...)` for gradient
boosting, which has no `class_weight` parameter. See
`scripts/compare_models.py` to reproduce.

| Model | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic regression | 0.114 | 0.746 | 0.198 | 0.675 | 0.175 |
| Random forest | 0.194 | 0.116 | 0.145 | **0.727** | 0.158 |
| Gradient boosting | 0.127 | 0.696 | **0.214** | 0.705 | **0.195** |

**There is no clean winner, and the metrics disagree with each other.**
Random forest has the best ROC-AUC - the best ranking ability across all
thresholds - but at the default 0.5 cutoff its recall collapses to
0.116: it would miss 88% of actual defect-introducing commits in
practice. Its `class_weight="balanced"` clearly does not rebalance the
decision threshold the way logistic regression's does for this model
type. Gradient boosting is the most balanced performer at the default
threshold - best F1, best PR-AUC, second-best ROC-AUC - making it the
strongest candidate of the three as currently configured, though still
far from precise enough to be useful on its own.

This points at classification threshold as an unexplored variable:
ROC-AUC and PR-AUC reflect ranking quality across every possible
threshold, while precision/recall/F1 above reflect only the default 0.5
cutoff. Random forest's strong ROC-AUC suggests it may separate the
classes well at *some* threshold other than 0.5 - tuned below.

## Threshold Tuning

For each model, the threshold is selected on a validation split carved
out of the training data (chronologically, like the train/test split
itself) by maximizing F1 - never on the test set, which would make the
final evaluation an estimate of how well the threshold fits that
specific test set rather than of real-world performance. The model is
then refit on the full training set and evaluated on the held-out test
set at both the default (0.5) and the selected threshold. See
`scripts/tune_threshold.py` to reproduce; `src/codeforecast/models/threshold.py`
implements the selection.

Validation split: 7,300 rows (210 positive) used to fit the
threshold-selection model, 1,825 rows (78 positive) used to select the
threshold. Test split unchanged (2,282 rows, 181 positive).

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic regression (default) | 0.500 | 0.114 | 0.746 | 0.198 | 0.675 | 0.175 |
| Logistic regression (tuned) | 0.654 | 0.294 | 0.138 | 0.188 | 0.675 | 0.175 |
| Random forest (default) | 0.500 | 0.205 | 0.127 | 0.157 | 0.727 | 0.158 |
| Random forest (tuned) | 0.040 | 0.129 | 0.856 | 0.225 | 0.727 | 0.158 |
| Gradient boosting (default) | 0.500 | 0.127 | 0.696 | 0.214 | 0.705 | 0.195 |
| Gradient boosting (tuned) | 0.772 | 0.212 | 0.287 | 0.244 | 0.705 | 0.195 |

ROC-AUC and PR-AUC are identical between a model's default and tuned
rows, as expected - they do not depend on threshold.

**Tuning confirmed the random forest hypothesis.** Its optimal threshold
is 0.040, far from 0.5. At that threshold recall jumps from 0.127 to
0.856 and F1 nearly doubles (0.157 to 0.225): the strong ROC-AUC was real
separation that the default threshold was simply not using.

**Gradient boosting (tuned) is the best single result measured in this
project so far** - F1 of 0.244, up from 0.214 untuned - though precision
(0.212) is still too low for this to be trusted on its own.

**Tuning is not a universal win.** Logistic regression's F1 slightly
*decreased* after tuning (0.198 to 0.188); the validation-selected
threshold shifted it toward higher precision and much lower recall, not
toward a better F1. Threshold tuning helped two of the three models
here, not all three - that is reported rather than implied away.

**A reproducibility caveat worth stating plainly:** this run's random
forest default-threshold numbers (precision 0.205, recall 0.127) differ
slightly from the Model Comparison section above (precision 0.194,
recall 0.116), measured three days earlier against the same code and
the same repo. The most likely cause is that `scrapy`'s real GitHub
history changed in that window - new commits, possibly newly-closed bug
issues - which shifts the dataset slightly. Numbers measured against a
live, actively-developed repository are not expected to be bit-for-bit
reproducible across different dates; only the trend and relative
comparisons should be treated as stable.

## Feature Expansion: History-Aware Features

Four history-aware features were added on top of the original six:
`max_file_age_days`, `max_prior_modifications`, `max_prior_contributors`,
and `max_prior_defect_count`, each computed from only strictly earlier
commits (no information from the future) and aggregated across a
commit's changed files by taking the maximum - the riskiest touched file
drives the score. See `src/codeforecast/features/history_features.py`.

The same `scripts/tune_threshold.py` run was repeated same-day against a
fresh clone, so these numbers are directly comparable to the Threshold
Tuning section above without the reproducibility caveat raised there.

| Model | Threshold | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Logistic regression (default) | 0.500 | 0.102 | 0.983 | 0.184 | 0.744 | 0.156 |
| Logistic regression (tuned) | 0.866 | 0.133 | 0.829 | 0.230 | 0.744 | 0.156 |
| Random forest (default) | 0.500 | 0.389 | 0.039 | 0.070 | 0.700 | 0.171 |
| Random forest (tuned) | 0.250 | 0.177 | 0.276 | 0.216 | 0.700 | 0.171 |
| Gradient boosting (default) | 0.500 | 0.117 | 0.580 | 0.195 | 0.672 | 0.129 |
| Gradient boosting (tuned) | 0.500 | 0.117 | 0.580 | 0.194 | 0.672 | 0.129 |

**These features did not clearly improve the baselines.** Logistic
regression's ROC-AUC improved meaningfully (0.675 to 0.744), and its
tuned F1 rose slightly (0.188 to 0.230). But random forest's ROC-AUC
dropped (0.727 to 0.700) and its tuned F1 fell (0.225 to 0.216); gradient
boosting's ROC-AUC also dropped (0.705 to 0.672) and its tuned F1 fell
from the project's best-so-far result (0.244 to 0.194). Gradient
boosting's validation-selected threshold came back at 0.500 this time -
identical to the default - meaning tuning found no better operating
point at all with the expanded feature set, unlike the previous run.

**The project's best-ever F1 regressed slightly with this change**: the
prior best (gradient boosting tuned, 0.244) is not beaten by any model
here (best is logistic regression tuned, 0.230). This is reported as a
negative result rather than reframed - adding more features is not a
free improvement, and four extra signals added model complexity without
a corresponding gain in the metric that matters most under severe class
imbalance.

A plausible explanation is overfitting risk from added dimensionality on
an already-small positive class (469 positives total), rather than the
features themselves being uninformative - `max_file_age_days` and
`max_prior_defect_count` are standard, well-motivated JIT defect
prediction signals in the literature. This has not been tested directly
(e.g. via feature-ablation or regularization strength) and is noted as an
open question rather than a conclusion.

The next step is to decide whether to investigate further (feature
ablation, regularization, code-complexity metrics) or move on to a
different part of the pipeline now that three baseline iterations have
been measured honestly.
