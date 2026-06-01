import pytest
import pandas as pd
import numpy as np
import sqlite3
from unittest.mock import patch, MagicMock
from datetime import date

from sepa_screener.data.db import init_db
from sepa_screener.engine.adhoc import analyze_stock


def _make_price_df(n: int = 260) -> pd.DataFrame:
    """Synthetic OHLCV with capital-letter columns (yfinance format)."""
    rng = np.random.default_rng(0)
    dates = pd.date_range('2025-06-01', periods=n, freq='B')
    close = 1000.0 * (1 + (rng.standard_normal(n) * 0.01).cumsum())
    return pd.DataFrame({
        'Open': close * 0.99,
        'High': close * 1.01,
        'Low': close * 0.98,
        'Close': close,
        'Volume': rng.integers(100_000, 1_000_000, n).astype(float),
    }, index=dates)


def _seed_price_cache(conn: sqlite3.Connection, n_stocks: int = 10) -> None:
    """Seed price_cache with dummy stocks so RS rank has a universe."""
    rng = np.random.default_rng(1)
    for i in range(n_stocks):
        sym = f'STOCK{i}'
        dates = pd.date_range('2025-06-01', periods=260, freq='B')
        closes = 500.0 * (1 + (rng.standard_normal(260) * 0.01).cumsum())
        for d, c in zip(dates, closes):
            conn.execute(
                "INSERT OR REPLACE INTO price_cache VALUES (?,?,?,?,?,?,?)",
                (sym, d.strftime('%Y-%m-%d'), float(c*0.99), float(c*1.01),
                 float(c*0.98), float(c), 100_000)
            )
    # Seed a regime score so _get_regime_from_db works
    conn.execute(
        "INSERT OR REPLACE INTO daily_scores "
        "(symbol, date, score_momentum, score_technical, score_fundamental, "
        "score_company, score_regime, total_score, signal, trend_template_count, "
        "vcp_contractions, vcp_confidence, code33_quarters, eps_surprise_pct, "
        "quality_flags, data_missing) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ('DUMMY', '2025-12-01', 10, 10, 10, 10, 15, 55, 'WATCHLIST', 6, 1, 'LOW', 1, 5.0, 0, 0)
    )
    conn.commit()


def _make_mock_fetch_prices(price_df):
    def _fetch(yf_symbols, period='1y'):
        sym = yf_symbols[0] if yf_symbols else None
        return {sym: price_df} if sym else {}
    return _fetch


def test_analyze_stock_returns_none_when_price_fetch_fails():
    conn = init_db(':memory:')
    with patch('sepa_screener.engine.adhoc.fetch_prices', return_value={}):
        result = analyze_stock('MISSING', conn)
    assert result is None


def test_analyze_stock_returns_none_when_insufficient_data():
    conn = init_db(':memory:')
    short_df = _make_price_df(50)
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(short_df)):
        result = analyze_stock('SHORT', conn)
    assert result is None


def test_analyze_stock_returns_scored_dict():
    conn = init_db(':memory:')
    _seed_price_cache(conn)
    price_df = _make_price_df(260)
    fund_data = {
        'eps': [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
        'revenue': [100.0, 90.0, 80.0, 70.0, 60.0, 50.0],
        'margin': [10.0, 9.0, 8.0, 7.0, 6.0, 5.0],
        'quality_flags': 0,
    }
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(price_df)), \
         patch('sepa_screener.engine.adhoc.fetch_fundamentals', return_value=fund_data):
        result = analyze_stock('TESTCO', conn)

    assert result is not None
    assert result['symbol'] == 'TESTCO'
    assert 'total_score' in result
    assert 'signal' in result
    assert result['signal'] in ('STRONG BUY', 'BUY', 'WATCHLIST', 'HOLD', 'AVOID')
    assert 0 <= result['total_score'] <= 100


def test_analyze_stock_saves_to_price_cache():
    conn = init_db(':memory:')
    _seed_price_cache(conn)
    price_df = _make_price_df(260)
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(price_df)), \
         patch('sepa_screener.engine.adhoc.fetch_fundamentals', return_value=None):
        analyze_stock('CACHEME', conn)

    rows = conn.execute(
        "SELECT COUNT(*) FROM price_cache WHERE symbol='CACHEME'"
    ).fetchone()[0]
    assert rows == 260


def test_analyze_stock_saves_to_daily_scores():
    conn = init_db(':memory:')
    _seed_price_cache(conn)
    price_df = _make_price_df(260)
    today = date.today().strftime('%Y-%m-%d')
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(price_df)), \
         patch('sepa_screener.engine.adhoc.fetch_fundamentals', return_value=None):
        analyze_stock('SCOREME', conn)

    row = conn.execute(
        "SELECT symbol FROM daily_scores WHERE symbol='SCOREME' AND date=?",
        (today,)
    ).fetchone()
    assert row is not None


def test_analyze_stock_rs_rank_is_0_to_100():
    conn = init_db(':memory:')
    _seed_price_cache(conn)
    price_df = _make_price_df(260)
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(price_df)), \
         patch('sepa_screener.engine.adhoc.fetch_fundamentals', return_value=None):
        result = analyze_stock('RANKME', conn)

    assert result is not None
    assert 0 <= result['score_momentum'] <= 20


def test_analyze_stock_graceful_when_no_regime_in_db():
    conn = init_db(':memory:')
    # No price_cache seeding, no daily_scores — regime defaults to Correction
    price_df = _make_price_df(260)
    with patch('sepa_screener.engine.adhoc.fetch_prices',
               side_effect=_make_mock_fetch_prices(price_df)), \
         patch('sepa_screener.engine.adhoc.fetch_fundamentals', return_value=None):
        result = analyze_stock('NOREGIME', conn)
    # Should not raise — returns a valid result or None
    if result is not None:
        assert 0 <= result['total_score'] <= 100
