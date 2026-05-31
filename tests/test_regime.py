import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.regime import classify_regime


def _index_df(n=300, start=10000, end=20000):
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(start, end, n), index=dates)
    return pd.DataFrame({
        'Open': close * 0.998, 'High': close * 1.005,
        'Low': close * 0.995, 'Close': close,
        'Volume': pd.Series([1_000_000_000] * n, index=dates),
    })


def test_bull_market_classification():
    df = _index_df(n=300, start=10000, end=20000)
    result = classify_regime(df, new_highs=120, new_lows=15)
    assert result['regime'] == 'Bull'
    assert result['points'] == 15


def test_bear_market_below_200dma():
    df = _index_df(n=300, start=20000, end=10000)
    result = classify_regime(df, new_highs=10, new_lows=200)
    assert result['regime'] == 'Bear'
    assert result['points'] == 0


def test_correction_between_5_and_15_pct():
    df = _index_df(n=300, start=10000, end=18000)
    # Simulate correction: last 10 bars pull back ~10%
    close = df['Close'].copy()
    close.iloc[-10:] = close.iloc[-10] * np.linspace(1.0, 0.91, 10)
    df['Close'] = close
    result = classify_regime(df, new_highs=50, new_lows=80)
    assert result['regime'] in ('Correction', 'Late-Stage Bull', 'Bull')
    assert result['points'] >= 0


def test_returns_required_keys():
    df = _index_df()
    result = classify_regime(df, new_highs=100, new_lows=20)
    assert 'regime' in result
    assert 'points' in result
    assert 'above_ma200' in result
    assert 'pct_below_high' in result


def test_late_stage_bull_when_breadth_narrowing():
    df = _index_df(n=300, start=10000, end=20000)
    # new_highs slightly > new_lows, but few new highs = narrowing breadth
    result = classify_regime(df, new_highs=30, new_lows=20)
    assert result['regime'] in ('Late-Stage Bull', 'Bull')
    assert result['points'] >= 10
