import logging
import sqlite3
from datetime import date
from typing import Optional

import pandas as pd

from sepa_screener.data.fetcher import (
    fetch_prices, compute_price_indicators, fetch_fundamentals,
)
from sepa_screener.data.db import (
    upsert_stock, upsert_score, upsert_fundamentals, get_fundamentals,
)
from sepa_screener.engine.trend_template import check_trend_template
from sepa_screener.engine.vcp import detect_vcp
from sepa_screener.engine.fundamentals import compute_fundamentals
from sepa_screener.engine.scoring import score_stock

logger = logging.getLogger(__name__)


def _get_regime_from_db(conn: sqlite3.Connection) -> dict:
    """Read latest market regime from stored daily_scores."""
    row = conn.execute(
        "SELECT score_regime FROM daily_scores ORDER BY date DESC LIMIT 1"
    ).fetchone()
    if row is None:
        return {'regime': 'Correction', 'points': 5}
    pts = int(row['score_regime'])
    regime_map = {15: 'Bull', 10: 'Late-Stage Bull', 5: 'Correction', 0: 'Bear'}
    return {'regime': regime_map.get(pts, 'Correction'), 'points': pts}


def _compute_rs_rank(
    nse_symbol: str,
    price_df: pd.DataFrame,
    conn: sqlite3.Connection,
) -> float:
    """
    Rank nse_symbol's 6-month return (126 bars) as a percentile (0-100)
    against all symbols currently stored in price_cache.
    Returns 50.0 if universe is too small.
    """
    if len(price_df) < 126:
        return 50.0

    new_return = (
        price_df['Close'].iloc[-1] / price_df['Close'].iloc[-126] - 1
    ) * 100

    cache_df = pd.read_sql(
        "SELECT symbol, date, close FROM price_cache ORDER BY symbol, date",
        conn,
    )
    if cache_df.empty:
        return 50.0

    def _sym_return(grp: pd.DataFrame) -> Optional[float]:
        grp = grp.sort_values('date')
        if len(grp) < 126:
            return None
        return float((grp['close'].iloc[-1] / grp['close'].iloc[-126] - 1) * 100)

    universe = (
        cache_df[cache_df['symbol'] != nse_symbol]
        .groupby('symbol', group_keys=False)
        .apply(_sym_return)
        .dropna()
    )
    if universe.empty:
        return 50.0

    combined = pd.concat([universe, pd.Series({nse_symbol: new_return})])
    pct_rank = float(combined.rank(pct=True)[nse_symbol] * 100)
    return round(pct_rank, 1)


def analyze_stock(
    nse_symbol: str,
    conn: sqlite3.Connection,
) -> Optional[dict]:
    """
    Run full SEPA analysis on a single NSE stock on demand.

    Fetches 1-year price data, runs trend template + VCP + fundamentals + scoring,
    stores results to price_cache and daily_scores, and returns the score record.

    Args:
        nse_symbol: NSE ticker without exchange suffix (e.g. 'TCS', 'RELIANCE')
        conn:       Open SQLite connection (from init_db)

    Returns:
        Score record dict (same shape as get_latest_scores rows) or None on failure.
    """
    yf_sym = f"{nse_symbol}.NS"

    price_dict = fetch_prices([yf_sym], period='1y')
    if not price_dict or yf_sym not in price_dict:
        logger.warning("adhoc: no price data for %s", nse_symbol)
        return None

    price_df = price_dict[yf_sym]
    if len(price_df) < 100:
        logger.warning("adhoc: insufficient data for %s (%d rows)", nse_symbol, len(price_df))
        return None

    price_df = compute_price_indicators(price_df)

    rs_rank = _compute_rs_rank(nse_symbol, price_df, conn)
    regime_result = _get_regime_from_db(conn)

    # Save to price_cache (lowercase columns to match schema)
    price_records = [
        (
            nse_symbol,
            str(idx.date()),
            float(row['Open']),
            float(row['High']),
            float(row['Low']),
            float(row['Close']),
            int(row['Volume']) if pd.notna(row['Volume']) else 0,
        )
        for idx, row in price_df.iterrows()
    ]
    conn.executemany(
        "INSERT OR REPLACE INTO price_cache VALUES (?,?,?,?,?,?,?)",
        price_records,
    )
    conn.commit()

    trend_result = check_trend_template(price_df, rs_rank)
    vcp_result = detect_vcp(price_df)

    fund_data = get_fundamentals(conn, nse_symbol)
    if fund_data is None:
        raw_fund = fetch_fundamentals(nse_symbol)
        if raw_fund:
            upsert_fundamentals(conn, nse_symbol, raw_fund)
            fund_data = raw_fund
        else:
            fund_data = {
                'eps': [None] * 6,
                'revenue': [None] * 6,
                'margin': [None] * 6,
                'quality_flags': 0,
            }
    fund_data.setdefault('quality_flags', 0)

    fund_result = compute_fundamentals(fund_data)

    upsert_stock(conn, nse_symbol, nse_symbol, 'Ad-hoc', 'Ad-hoc', 'B')

    score_result = score_stock(
        symbol=nse_symbol,
        trend_result=trend_result,
        vcp_result=vcp_result,
        fund_result=fund_result,
        company_category='B',
        industry_group_rank=None,
        regime_result=regime_result,
        rs_rank=rs_rank,
    )

    today = date.today().strftime('%Y-%m-%d')
    record = {
        'symbol': nse_symbol,
        'date': today,
        **score_result,
        'trend_template_count': trend_result['criteria_met'],
        'vcp_contractions': vcp_result['contraction_count'],
        'vcp_confidence': vcp_result['confidence'],
        'code33_quarters': fund_result['code33_quarters'],
        'eps_surprise_pct': fund_result['eps_surprise_pct'],
        'quality_flags': fund_result['quality_flags'],
        'data_missing': 0,
        # Extra fields expected by _render_detail
        'name': nse_symbol,
        'sector': 'Ad-hoc',
        'industry_group': 'Ad-hoc',
        'company_category': 'B',
    }
    upsert_score(conn, record)

    return record
