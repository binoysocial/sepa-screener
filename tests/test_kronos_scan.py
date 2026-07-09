import pytest
import numpy as np
import pandas as pd
from unittest.mock import patch, MagicMock

from sepa_screener.data.db import init_db, get_kronos_forecast_by_len
from sepa_screener.engine.kronos_scan import scan_nse500


def _make_price_rows(n: int = 450) -> list[dict]:
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    rng = np.random.default_rng(0)
    prices = 100.0 * (1 + (rng.standard_normal(n) * 0.01).cumsum())
    return [
        {
            'date': d.strftime('%Y-%m-%d'),
            'open': float(p * 0.99), 'high': float(p * 1.01),
            'low': float(p * 0.98), 'close': float(p),
            'volume': 100_000,
        }
        for d, p in zip(dates, prices)
    ]


def _make_forecast_result(pred_len: int = 20, ret: float = 5.0) -> dict:
    df = pd.DataFrame(
        {
            'open': [101.0] * pred_len, 'high': [103.0] * pred_len,
            'low': [99.0] * pred_len, 'close': [102.0] * pred_len,
            'volume': [100_000] * pred_len, 'amount': [0.0] * pred_len,
        },
        index=pd.bdate_range('2025-06-10', periods=pred_len),
    )
    return {
        'forecast_df': df, 'expected_return_pct': ret,
        'direction': 'UP', 'pred_len': pred_len, 'last_close': 99.5,
    }


NSE_SYMBOLS = [
    {'symbol': 'TCS', 'name': 'Tata Consultancy', 'sector': 'IT', 'industry_group': 'IT'},
    {'symbol': 'INFY', 'name': 'Infosys', 'sector': 'IT', 'industry_group': 'IT'},
]


def test_scan_yields_progress_tuples():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(450)
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast',
               return_value=_make_forecast_result(pred_len=20)):
        tuples = list(scan_nse500(conn, pred_lens=[20]))
    assert tuples[0] == (1, 2, 'TCS')
    assert tuples[1] == (2, 2, 'INFY')


def test_scan_caches_both_pred_lens():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(450)
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast',
               side_effect=lambda rows, pred_len: _make_forecast_result(pred_len=pred_len)):
        list(scan_nse500(conn, pred_lens=[20, 60]))
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is not None
    assert get_kronos_forecast_by_len(conn, 'TCS', 60) is not None
    assert get_kronos_forecast_by_len(conn, 'INFY', 20) is not None
    assert get_kronos_forecast_by_len(conn, 'INFY', 60) is not None


def test_scan_skips_symbol_with_insufficient_price_data():
    conn = init_db(':memory:')
    short_rows = _make_price_rows(30)
    mock_forecast = MagicMock()
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=short_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', mock_forecast):
        list(scan_nse500(conn, pred_lens=[20]))
    mock_forecast.assert_not_called()
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is None


def test_scan_resumes_skipping_cached():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(450)
    call_count = {'n': 0}

    def counting(rows, pred_len):
        call_count['n'] += 1
        return _make_forecast_result(pred_len=pred_len)

    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 2

    call_count['n'] = 0
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 0  # all cached


def test_scan_force_reruns_cached():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(450)
    call_count = {'n': 0}

    def counting(rows, pred_len):
        call_count['n'] += 1
        return _make_forecast_result(pred_len=pred_len)

    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20]))
    assert call_count['n'] == 2

    call_count['n'] = 0
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', side_effect=counting):
        list(scan_nse500(conn, pred_lens=[20], force=True))
    assert call_count['n'] == 2  # force ignores cache


def test_scan_raises_when_nse_fetch_fails():
    conn = init_db(':memory:')
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=[]):
        with pytest.raises(RuntimeError, match='Failed to fetch NSE 500 symbol list'):
            list(scan_nse500(conn))


def test_scan_handles_none_forecast():
    conn = init_db(':memory:')
    price_rows = _make_price_rows(450)
    with patch('sepa_screener.engine.kronos_scan.get_nifty500_symbols', return_value=NSE_SYMBOLS), \
         patch('sepa_screener.engine.kronos_scan.get_price_history', return_value=price_rows), \
         patch('sepa_screener.engine.kronos_scan.forecast', return_value=None):
        tuples = list(scan_nse500(conn, pred_lens=[20]))
    assert len(tuples) == 2                                      # still yields progress
    assert get_kronos_forecast_by_len(conn, 'TCS', 20) is None  # nothing stored
