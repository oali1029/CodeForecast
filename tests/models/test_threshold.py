import numpy as np
import pandas as pd

from codeforecast.models.threshold import select_best_f1_threshold
from codeforecast.models.train import FEATURE_COLUMNS


class _StubModel:
    def __init__(self, probabilities: list[float]) -> None:
        self._probabilities = np.array(probabilities)

    def predict_proba(self, x):
        return np.column_stack([1 - self._probabilities, self._probabilities])


def test_selects_threshold_with_perfect_f1_when_separable() -> None:
    # Probabilities 0.2, 0.4 belong to label 0; 0.6, 0.8 belong to label 1.
    # Thresholding at 0.6 achieves perfect precision and recall (F1 = 1.0);
    # every other candidate threshold (0.2, 0.4, 0.8) scores strictly lower.
    validation_frame = pd.DataFrame(
        {**{column: [0, 0, 0, 0] for column in FEATURE_COLUMNS}, "label": [0, 0, 1, 1]}
    )
    stub = _StubModel(probabilities=[0.2, 0.4, 0.6, 0.8])

    threshold = select_best_f1_threshold(stub, validation_frame)

    assert threshold == 0.6
