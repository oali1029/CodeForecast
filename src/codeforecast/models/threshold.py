"""Selects a classification threshold without looking at the test set.

Threshold selection uses a validation split carved out of the training
data (chronologically, like the train/test split itself), never the test
set. Optimizing a threshold directly against the test set would make the
final evaluation an estimate of how well the threshold fits that specific
test set, not of real-world performance - the same leakage concern that
motivates the chronological train/test split in the first place.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from codeforecast.models.train import FEATURE_COLUMNS


def select_best_f1_threshold(model, validation_frame: pd.DataFrame) -> float:
    """Returns the probability threshold that maximizes F1 on validation_frame.

    Assumes validation_frame contains at least one positive example;
    precision_recall_curve is degenerate otherwise.
    """
    probabilities = model.predict_proba(validation_frame[FEATURE_COLUMNS])[:, 1]
    labels = validation_frame["label"]

    precisions, recalls, thresholds = precision_recall_curve(labels, probabilities)
    f1_scores = 2 * precisions * recalls / (precisions + recalls + 1e-12)
    best_index = int(np.argmax(f1_scores[:-1]))
    return float(thresholds[best_index])
