from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression

from codeforecast.models.persistence import ModelBundle, load_model_bundle, save_model_bundle


def _fitted_model() -> LogisticRegression:
    model = LogisticRegression()
    x = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    y = [0, 0, 1, 1]
    model.fit(x, y)
    return model


def test_save_and_load_round_trips_predictions(tmp_path: Path) -> None:
    model = _fitted_model()
    bundle = ModelBundle(
        model=model,
        threshold=0.42,
        feature_columns=["a", "b"],
        model_type="logistic_regression",
        trained_at="2026-01-01T00:00:00+00:00",
        source_repo="owner/repo",
    )

    save_model_bundle(bundle, tmp_path / "bundle")
    loaded = load_model_bundle(tmp_path / "bundle")

    x = pd.DataFrame({"a": [1], "b": [1]})
    assert loaded.model.predict_proba(x)[0, 1] == model.predict_proba(x)[0, 1]


def test_save_and_load_preserves_metadata(tmp_path: Path) -> None:
    bundle = ModelBundle(
        model=_fitted_model(),
        threshold=0.73,
        feature_columns=["a", "b", "c"],
        model_type="gradient_boosting",
        trained_at="2026-02-02T00:00:00+00:00",
        source_repo="scrapy/scrapy",
    )

    save_model_bundle(bundle, tmp_path / "bundle")
    loaded = load_model_bundle(tmp_path / "bundle")

    assert loaded.threshold == 0.73
    assert loaded.feature_columns == ["a", "b", "c"]
    assert loaded.model_type == "gradient_boosting"
    assert loaded.trained_at == "2026-02-02T00:00:00+00:00"
    assert loaded.source_repo == "scrapy/scrapy"
