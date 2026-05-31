import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.trend_template import check_trend_template


def _make_df(n=300, start=100, end=200):
    """Create a smoothly rising OHLCV DataFrame."""
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(start, end, n), index=dates)
    df = pd.DataFrame({
        'Open': close * 0.998,
        'High': close * 1.005,
        'Low': close * 0.995,
        'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    return df


def test_all_8_criteria_pass_on_uptrend():
    df = _make_df(n=300, start=100, end=200)
    result = check_trend_template(df, rs_rank=80.0)
    assert result['criteria_met'] == 8
    assert result['passes'] is True


def test_downtrend_fails_multiple_criteria():
    df = _make_df(n=300, start=200, end=100)
    result = check_trend_template(df, rs_rank=80.0)
    assert result['criteria']['c1_price_above_ma150_ma200'] is False
    assert result['passes'] is False


def test_low_rs_rank_fails_criterion_8():
    df = _make_df(n=300, start=100, end=200)
    result = check_trend_template(df, rs_rank=50.0)
    assert result['criteria']['c8_rs_rank_above_70'] is False
    assert result['criteria_met'] == 7
    assert result['passes'] is False


def test_returns_all_8_criteria_keys():
    df = _make_df()
    result = check_trend_template(df, rs_rank=75.0)
    for i in range(1, 9):
        assert f'c{i}' in ''.join(result['criteria'].keys())


def test_price_130pct_above_52w_low():
    # Price exactly at 129% of 52-week low — criterion 6 should fail
    df = _make_df(n=300, start=100, end=200)
    # Manually set last price to 1.29x of the min
    df.loc[df.index[-1], 'Close'] = df['Close'].min() * 1.29
    result = check_trend_template(df, rs_rank=75.0)
    assert result['criteria']['c6_price_130pct_52w_low'] is False


def test_price_below_75pct_52w_high():
    df = _make_df(n=300, start=100, end=200)
    # Set last price to 74% of max
    df.loc[df.index[-1], 'Close'] = df['Close'].max() * 0.74
    result = check_trend_template(df, rs_rank=75.0)
    assert result['criteria']['c7_price_75pct_52w_high'] is False


def test_requires_minimum_252_rows():
    df = _make_df(n=100)
    result = check_trend_template(df, rs_rank=75.0)
    assert result['passes'] is False
    assert result['error'] == 'insufficient_data'
