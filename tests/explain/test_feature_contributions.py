import math

import pandas as pd
import pytest

from codeforecast.explain.feature_contributions import explain_prediction
from codeforecast.models.persistence import ModelBundle
from codeforecast.models.train import FEATURE_COLUMNS, train_logistic_regression_baseline


def _zero_feature_frame(n_rows: int) -> pd.DataFrame:
    return pd.DataFrame({column: [0] * n_rows for column in FEATURE_COLUMNS})


def _bundle() -> ModelBundle:
    train_frame = _zero_feature_frame(6)
    train_frame["lines_added"] = [0, 0, 0, 10, 10, 10]
    train_frame["message_length"] = [1, 2, 3, 1, 2, 3]
    train_frame["label"] = [0, 0, 0, 1, 1, 1]

    model = train_logistic_regression_baseline(train_frame)
    return ModelBundle(
        model=model,
        threshold=0.5,
        feature_columns=FEATURE_COLUMNS,
        model_type="logistic_regression",
        trained_at="2026-01-01T00:00:00+00:00",
        source_repo="owner/repo",
    )


def _zero_features() -> dict[str, float]:
    return dict.fromkeys(FEATURE_COLUMNS, 0)


def test_contributions_sum_to_logit() -> None:
    bundle = _bundle()
    features = _zero_features() | {"lines_added": 10, "message_length": 2}

    contributions = explain_prediction(bundle, features)

    classifier = bundle.model.named_steps["classifier"]
    row = pd.DataFrame([features])[FEATURE_COLUMNS]
    probability = bundle.model.predict_proba(row)[0, 1]
    expected_logit = math.log(probability / (1 - probability))

    total = sum(item.contribution for item in contributions) + classifier.intercept_[0]
    assert total == pytest.approx(expected_logit)


def test_contributions_ranked_by_magnitude_and_include_value() -> None:
    bundle = _bundle()
    features = _zero_features() | {"lines_added": 10, "message_length": 2}

    contributions = explain_prediction(bundle, features)

    assert contributions[0].feature_name == "lines_added"
    assert contributions[0].contribution > 0
    assert contributions[0].value == 10


def test_explain_prediction_rejects_non_logistic_regression() -> None:
    bundle = ModelBundle(
        model=None,
        threshold=0.5,
        feature_columns=FEATURE_COLUMNS,
        model_type="random_forest",
        trained_at="2026-01-01T00:00:00+00:00",
        source_repo="owner/repo",
    )

    with pytest.raises(ValueError, match="only supports logistic_regression"):
        explain_prediction(bundle, _zero_features())
