from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsforecast")

from statsforecast.models import Naive, SeasonalNaive

NOTEBOOK_PATH = Path(__file__).resolve().parents[1] / "notebooks" / "naive.ipynb"
QUANTILE_LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
INVALID_SERIES_START = 100.0


class FailingNaive(Naive):
    """Naive model with one invalid value for the marked series."""

    invalid_value = np.nan

    def __init__(self):
        super().__init__(alias="FailingNaive")

    def forecast(self, y, h, X=None, X_future=None, level=None, fitted=False):
        result = super().forecast(y, h, X, X_future, level, fitted)
        if y[0] == INVALID_SERIES_START:
            result["hi-80"][-1] = self.invalid_value
        return result


def load_predictor_class() -> type:
    """Run the notebook cell that defines ``StatsForecastPredictor``."""
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"]]
    source = next(s for s in sources if "class StatsForecastPredictor" in s)
    namespace = {"__name__": __name__}
    exec(source, namespace)
    return namespace["StatsForecastPredictor"]


def predict(model_type: type, dataset: list[dict]) -> list:
    predictor_class = type(
        "Predictor", (load_predictor_class(),), {"ModelType": model_type}
    )
    predictor = predictor_class(
        prediction_length=6,
        season_length=4,
        freq="D",
        quantile_levels=QUANTILE_LEVELS,
        batch_size=2,
    )
    return list(predictor.predict(dataset))


@pytest.mark.parametrize("invalid_value", [np.nan, np.inf, -np.inf])
def test_invalid_forecasts_are_replaced_with_seasonal_naive(monkeypatch, invalid_value):
    monkeypatch.setattr(FailingNaive, "invalid_value", invalid_value)
    values = np.random.default_rng(0).normal(size=(3, 20)).astype(np.float32)
    values[1, 0] = INVALID_SERIES_START
    dataset = [
        {"item_id": str(i), "start": pd.Period("2024-01-01", "D"), "target": target}
        for i, target in enumerate(values)
    ]

    forecasts = predict(FailingNaive, dataset)

    naive = predict(Naive, dataset)
    seasonal_naive = predict(SeasonalNaive, dataset)
    expected = [naive[0], seasonal_naive[1], naive[2]]
    for forecast, expected_forecast in zip(forecasts, expected, strict=True):
        assert forecast.item_id == expected_forecast.item_id
        np.testing.assert_array_equal(
            forecast.forecast_array, expected_forecast.forecast_array
        )


def test_median_is_exact_for_wide_intervals():
    target = np.random.default_rng(0).normal(scale=1e9, size=20).astype(np.float32)
    target[-1] = 0
    dataset = [
        {"item_id": "0", "start": pd.Period("2024-01-01", "D"), "target": target}
    ]

    forecast = predict(Naive, dataset)[0]

    np.testing.assert_array_equal(forecast.quantile(0.5), np.zeros(6))
