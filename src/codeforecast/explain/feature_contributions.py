"""Explains a logistic regression prediction via exact feature contributions.

For a scikit-learn Pipeline of StandardScaler + LogisticRegression, the
predicted log-odds is exactly:

    logit = intercept + sum(coefficient_i * standardized_feature_i)

So each feature's contribution to the prediction can be read directly off
the fitted model - no approximation technique (e.g. SHAP) is needed for a
linear model. This only supports logistic regression; random forest and
gradient boosting would need a different technique and are out of scope.
"""

from __future__ import annotations

from dataclasses import dataclass

from codeforecast.models.persistence import ModelBundle


@dataclass(frozen=True)
class FeatureContribution:
    feature_name: str
    value: float
    contribution: float


def explain_prediction(
    bundle: ModelBundle, features: dict[str, float]
) -> list[FeatureContribution]:
    if bundle.model_type != "logistic_regression":
        raise ValueError(
            "explain_prediction only supports logistic_regression models, "
            f"got: {bundle.model_type}"
        )

    scaler = bundle.model.named_steps["scaler"]
    classifier = bundle.model.named_steps["classifier"]

    contributions = []
    for index, feature_name in enumerate(bundle.feature_columns):
        value = features[feature_name]
        standardized = (value - scaler.mean_[index]) / scaler.scale_[index]
        contribution = classifier.coef_[0][index] * standardized
        contributions.append(
            FeatureContribution(feature_name=feature_name, value=value, contribution=contribution)
        )

    return sorted(contributions, key=lambda item: abs(item.contribution), reverse=True)
