import numpy as np
import pandas as pd

from codeforecast.models.train import (
    FEATURE_COLUMNS,
    chronological_train_test_split,
    evaluate_model,
    train_gradient_boosting_baseline,
    train_logistic_regression_baseline,
    train_random_forest_baseline,
)


class _StubModel:
    def __init__(self, predictions: list[int], probabilities: list[float]) -> None:
        self._predictions = np.array(predictions)
        self._probabilities = np.array(probabilities)

    def predict(self, x):
        return self._predictions

    def predict_proba(self, x):
        return np.column_stack([1 - self._probabilities, self._probabilities])


def _frame_with_timestamps(timestamps: list[int]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "commit_hash": [f"c{i}" for i in range(len(timestamps))],
            "authored_datetime": timestamps,
            "label": [0] * len(timestamps),
        }
    )


def test_chronological_split_respects_order_and_ratio() -> None:
    frame = _frame_with_timestamps(list(range(8)))

    train, test = chronological_train_test_split(frame, test_size=0.25)

    assert len(train) == 6
    assert len(test) == 2
    assert list(train["authored_datetime"]) == [0, 1, 2, 3, 4, 5]
    assert list(test["authored_datetime"]) == [6, 7]


def _trivially_separable_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "lines_added": [0, 0, 100, 100],
            "lines_deleted": [0, 0, 0, 0],
            "churn": [0, 0, 100, 100],
            "files_changed_count": [1, 1, 1, 1],
            "message_length": [10, 10, 10, 10],
            "modifies_test_file": [0, 0, 0, 0],
            "label": [0, 0, 1, 1],
        }
    )


def test_logistic_regression_baseline_fits_a_trivially_separable_case() -> None:
    train_frame = _trivially_separable_frame()

    model = train_logistic_regression_baseline(train_frame)
    predictions = model.predict(train_frame[FEATURE_COLUMNS])

    assert list(predictions) == [0, 0, 1, 1]


def test_random_forest_baseline_fits_a_trivially_separable_case() -> None:
    train_frame = _trivially_separable_frame()

    model = train_random_forest_baseline(train_frame)
    predictions = model.predict(train_frame[FEATURE_COLUMNS])

    assert list(predictions) == [0, 0, 1, 1]


def test_gradient_boosting_baseline_fits_a_trivially_separable_case() -> None:
    train_frame = _trivially_separable_frame()

    model = train_gradient_boosting_baseline(train_frame)
    predictions = model.predict(train_frame[FEATURE_COLUMNS])

    assert list(predictions) == [0, 0, 1, 1]


def test_evaluate_model_computes_expected_metrics() -> None:
    test_frame = pd.DataFrame(
        {
            "lines_added": [0, 0, 0, 0],
            "lines_deleted": [0, 0, 0, 0],
            "churn": [0, 0, 0, 0],
            "files_changed_count": [0, 0, 0, 0],
            "message_length": [0, 0, 0, 0],
            "modifies_test_file": [0, 0, 0, 0],
            "label": [0, 0, 1, 1],
        }
    )
    stub = _StubModel(predictions=[0, 1, 1, 1], probabilities=[0.1, 0.6, 0.9, 0.8])

    result = evaluate_model(stub, test_frame)

    assert result.precision == 2 / 3
    assert result.recall == 1.0
    assert round(result.f1, 4) == 0.8
    assert result.roc_auc == 1.0
    assert result.pr_auc == 1.0
    assert result.confusion_matrix == ((1, 1), (0, 2))
