import pandas as pd
import pytest
from sepa_screener.data.db import init_db, upsert_kronos_forecast, get_kronos_forecast


def _make_result() -> dict:
    forecast_df = pd.DataFrame(
        {
            'open': [101.0] * 5,
            'high': [103.0] * 5,
            'low': [99.0] * 5,
            'close': [102.0] * 5,
            'volume': [100_000] * 5,
            'amount': [0.0] * 5,
        },
        index=pd.bdate_range('2025-06-10', periods=5),
    )
    return {
        'forecast_df': forecast_df,
        'expected_return_pct': 2.5,
        'direction': 'UP',
        'pred_len': 5,
        'last_close': 99.5,
    }


def test_get_kronos_forecast_returns_none_when_no_data():
    conn = init_db(":memory:")
    assert get_kronos_forecast(conn, 'MISSING') is None


def test_upsert_and_get_roundtrip():
    conn = init_db(":memory:")
    result = _make_result()
    upsert_kronos_forecast(conn, 'TCS', result)
    retrieved = get_kronos_forecast(conn, 'TCS')
    assert retrieved is not None
    assert retrieved['direction'] == 'UP'
    assert retrieved['expected_return_pct'] == 2.5
    assert retrieved['pred_len'] == 5
    assert len(retrieved['forecast_df']) == 5


def test_upsert_overwrites_existing():
    conn = init_db(":memory:")
    result1 = _make_result()
    upsert_kronos_forecast(conn, 'TCS', result1)

    result2 = _make_result()
    result2['direction'] = 'DOWN'
    result2['expected_return_pct'] = -1.2
    upsert_kronos_forecast(conn, 'TCS', result2)

    retrieved = get_kronos_forecast(conn, 'TCS')
    assert retrieved['direction'] == 'DOWN'
    assert retrieved['expected_return_pct'] == -1.2


def test_get_different_symbols_independent():
    conn = init_db(":memory:")
    r1 = _make_result()
    r2 = _make_result()
    r2['direction'] = 'DOWN'
    r2['expected_return_pct'] = -3.0
    upsert_kronos_forecast(conn, 'TCS', r1)
    upsert_kronos_forecast(conn, 'INFY', r2)

    assert get_kronos_forecast(conn, 'TCS')['direction'] == 'UP'
    assert get_kronos_forecast(conn, 'INFY')['direction'] == 'DOWN'
