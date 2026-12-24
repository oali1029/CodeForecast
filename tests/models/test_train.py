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
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = np.array(probabilities)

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


def _zero_feature_frame(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({column: [0] * n_rows for column in FEATURE_COLUMNS})


def _trivially_separable_frame() -> pd.DataFrame:
    frame = _zero_feature_frame(4)
    frame["lines_added"] = [0, 0, 100, 100]
    frame["churn"] = [0, 0, 100, 100]
    frame["label"] = [0, 0, 1, 1]
    return frame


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
    test_frame = _zero_feature_frame(4)
    test_frame["label"] = [0, 0, 1, 1]
    stub = _StubModel(probabilities=[0.1, 0.6, 0.9, 0.8])

    result = evaluate_model(stub, test_frame)

    assert result.precision == 2 / 3
    assert result.recall == 1.0
    assert round(result.f1, 4) == 0.8
    assert result.roc_auc == 1.0
    assert result.pr_auc == 1.0
    assert result.confusion_matrix == ((1, 1), (0, 2))


def test_evaluate_model_respects_custom_threshold() -> None:
    test_frame = _zero_feature_frame(4)
    test_frame["label"] = [0, 0, 1, 1]
    stub = _StubModel(probabilities=[0.1, 0.6, 0.9, 0.8])

    # Raising the threshold above 0.6 should stop that example from being
    # predicted positive, improving precision to perfect at this threshold.
    result = evaluate_model(stub, test_frame, threshold=0.65)

    assert result.precision == 1.0
    assert result.recall == 1.0
    assert result.confusion_matrix == ((2, 0), (0, 2))
    # Threshold-independent ranking metrics must not move with the threshold.
    assert result.roc_auc == 1.0
    assert result.pr_auc == 1.0
