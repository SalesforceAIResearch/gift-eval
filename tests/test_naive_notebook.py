import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

from statsforecast.models import Naive, SeasonalNaive

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "naive.ipynb"


class FailingNaive(Naive):
    """Naive model with one invalid value for a series that starts with 100."""

    def __init__(self, invalid_value):
        super().__init__(alias="FailingNaive")
        self.invalid_value = invalid_value

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        result = super().forecast(y, h, X, X_future, level, fitted)
        if y[0] == 100:
            result["hi-80"][-1] = self.invalid_value
        return result


def predict(model_type, targets, **model_params):
    """Forecast with the ``StatsForecastPredictor`` class of the notebook."""
    cells = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells]
    namespace = {"__name__": __name__}
    exec(next(s for s in sources if "class StatsForecastPredictor" in s), namespace)
    predictor_class = namespace["StatsForecastPredictor"]
    predictor_class.ModelType = model_type
    predictor = predictor_class(
        prediction_length=6,
        season_length=4,
        freq="D",
        quantile_levels=[0.1, 0.5, 0.9],
        batch_size=2,
        **model_params,
    )
    start = pd.Period("2024-01-01", "D")
    dataset = [{"item_id": "a", "start": start, "target": y} for y in targets]
    return [forecast.forecast_array for forecast in predictor.predict(dataset)]


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_invalid_forecasts_are_replaced_with_seasonal_naive(invalid_value):
    targets = np.random.default_rng(0).normal(size=(3, 20))
    targets[1, 0] = 100

    forecasts = predict(FailingNaive, targets, invalid_value=invalid_value)

    expected = predict(Naive, targets)
    expected[1] = predict(SeasonalNaive, targets)[1]
    np.testing.assert_array_equal(forecasts, expected)


def test_median_is_exact_for_wide_intervals():
    target = np.random.default_rng(0).normal(scale=1e9, size=20)
    target[-1] = 0

    mean, _, median, _ = predict(Naive, [target])[0]

    np.testing.assert_array_equal(median, mean)
