"""Trains and evaluates defect-risk baseline models.

The train/test split is chronological, not random: a commit's defect risk
must be predictable from commits that came before it, not from commits
that happen to come later in the same dataset. Class imbalance (the
defective class is a small minority, per docs/labeling-methodology.md) is
addressed for every model, but not identically: LogisticRegression and
RandomForestClassifier accept class_weight="balanced" directly;
GradientBoostingClassifier does not expose class_weight at all, so it is
balanced via an explicit sample_weight at fit time instead. Evaluation
reports precision, recall, F1, ROC-AUC, PR-AUC, and the confusion matrix -
accuracy alone would be misleading on this imbalance.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

FEATURE_COLUMNS = [
    "lines_added",
    "lines_deleted",
    "churn",
    "files_changed_count",
    "message_length",
    "modifies_test_file",
    "max_file_age_days",
    "max_prior_modifications",
    "max_prior_contributors",
    "max_prior_defect_count",
]


@dataclass(frozen=True)
class EvaluationResult:
    precision: float
    recall: float
    f1: float
    roc_auc: float
    pr_auc: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]]


def chronological_train_test_split(
    frame: pd.DataFrame, test_size: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Splits a chronologically-ordered frame by position, not randomly.

    Assumes frame is already sorted oldest-first, as build_training_dataset
    returns it.
    """
    split_index = int(len(frame) * (1 - test_size))
    train = frame.iloc[:split_index].reset_index(drop=True)
    test = frame.iloc[split_index:].reset_index(drop=True)
    return train, test


def train_logistic_regression_baseline(train_frame: pd.DataFrame) -> Pipeline:
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(class_weight="balanced", max_iter=1000)),
        ]
    )
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["label"])
    return model


def train_random_forest_baseline(train_frame: pd.DataFrame) -> RandomForestClassifier:
    model = RandomForestClassifier(class_weight="balanced", random_state=42)
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["label"])
    return model


def train_gradient_boosting_baseline(train_frame: pd.DataFrame) -> GradientBoostingClassifier:
    model = GradientBoostingClassifier(random_state=42)
    sample_weight = compute_sample_weight("balanced", train_frame["label"])
    model.fit(train_frame[FEATURE_COLUMNS], train_frame["label"], sample_weight=sample_weight)
    return model


def evaluate_model(
    model: Pipeline, test_frame: pd.DataFrame, threshold: float = 0.5
) -> EvaluationResult:
    """Evaluates a fitted model at a given probability threshold.

    ROC-AUC and PR-AUC are threshold-independent ranking metrics and will
    not change with `threshold`; only precision, recall, F1, and the
    confusion matrix depend on it.
    """
    x_test = test_frame[FEATURE_COLUMNS]
    y_test = test_frame["label"]
    y_proba = model.predict_proba(x_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
    return EvaluationResult(
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
        roc_auc=roc_auc_score(y_test, y_proba),
        pr_auc=average_precision_score(y_test, y_proba),
        confusion_matrix=tuple(tuple(row) for row in matrix.tolist()),
    )
