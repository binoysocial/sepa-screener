import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from sepa_screener.engine.kronos_forecast import forecast


def _make_price_rows(n: int = 300) -> list[dict]:
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    rng = np.random.default_rng(42)
    prices = 100.0 * (1 + (rng.standard_normal(n) * 0.01).cumsum())
    return [
        {
            'date': d.strftime('%Y-%m-%d'),
            'open': float(p * 0.99),
            'high': float(p * 1.01),
            'low': float(p * 0.98),
            'close': float(p),
            'volume': 100_000,
        }
        for d, p in zip(dates, prices)
    ]


def _make_mock_predictor(close_val: float = 102.0) -> MagicMock:
    pred_df = pd.DataFrame(
        {
            'open': [close_val * 0.99] * 20,
            'high': [close_val * 1.01] * 20,
            'low': [close_val * 0.98] * 20,
            'close': [close_val] * 20,
            'volume': [100_000] * 20,
            'amount': [0.0] * 20,
        },
        index=pd.bdate_range('2025-06-02', periods=20),
    )
    mock = MagicMock()
    mock.predict.return_value = pred_df
    return mock


def test_forecast_returns_none_for_empty_rows():
    assert forecast([]) is None


def test_forecast_returns_none_when_kronos_unavailable():
    with patch(
        'sepa_screener.engine.kronos_forecast._load_predictor',
        side_effect=RuntimeError("not found"),
    ):
        result = forecast(_make_price_rows())
    assert result is None


def test_forecast_returns_none_when_predict_raises():
    mock = MagicMock()
    mock.predict.side_effect = RuntimeError("GPU OOM")
    with patch('sepa_screener.engine.kronos_forecast._load_predictor', return_value=mock):
        result = forecast(_make_price_rows())
    assert result is None


def test_forecast_returns_correct_shape():
    rows = _make_price_rows(300)
    mock = _make_mock_predictor(close_val=102.0)
    with patch('sepa_screener.engine.kronos_forecast._load_predictor', return_value=mock):
        result = forecast(rows, pred_len=20)
    assert result is not None
    assert 'forecast_df' in result
    assert 'expected_return_pct' in result
    assert result['direction'] in ('UP', 'DOWN')
    assert result['pred_len'] == 20
    assert isinstance(result['last_close'], float)


def test_forecast_direction_up_when_pred_close_higher():
    rows = _make_price_rows(300)
    last_close = rows[-1]['close']
    mock = _make_mock_predictor(close_val=last_close * 1.10)
    with patch('sepa_screener.engine.kronos_forecast._load_predictor', return_value=mock):
        result = forecast(rows)
    assert result['direction'] == 'UP'
    assert result['expected_return_pct'] > 0


def test_forecast_direction_down_when_pred_close_lower():
    rows = _make_price_rows(300)
    last_close = rows[-1]['close']
    mock = _make_mock_predictor(close_val=last_close * 0.90)
    with patch('sepa_screener.engine.kronos_forecast._load_predictor', return_value=mock):
        result = forecast(rows)
    assert result['direction'] == 'DOWN'
    assert result['expected_return_pct'] < 0


def test_forecast_returns_none_when_columns_missing():
    rows = [{'date': '2024-01-01', 'close': 100.0}]
    mock = _make_mock_predictor()
    with patch('sepa_screener.engine.kronos_forecast._load_predictor', return_value=mock):
        result = forecast(rows)
    assert result is None
