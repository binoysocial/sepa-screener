import logging
import sqlite3
from typing import Generator, Optional

from sepa_screener.data.nse import get_nifty500_symbols
from sepa_screener.data.db import (
    get_price_history, upsert_kronos_forecast, get_kronos_forecast_by_len,
)
from sepa_screener.engine.kronos_forecast import forecast

logger = logging.getLogger(__name__)

_MIN_PRICE_ROWS = 400


def scan_nse500(
    conn: sqlite3.Connection,
    pred_lens: Optional[list[int]] = None,
    force: bool = False,
) -> Generator[tuple[int, int, str], None, None]:
    """
    Generator that scans NSE 500 stocks with Kronos forecasts.
    Yields (done, total, symbol) progress tuples.
    Skips symbols with fewer than 400 price rows in DB.
    Caches results; reruns only uncached pred_lens unless force=True.
    """
    if pred_lens is None:
        pred_lens = [20, 60]

    symbols_data = get_nifty500_symbols()
    if not symbols_data:
        raise RuntimeError('Failed to fetch NSE 500 symbol list')

    symbols = [s['symbol'] for s in symbols_data]
    total = len(symbols)

    for done, symbol in enumerate(symbols, 1):
        rows = None
        for pred_len in pred_lens:
            if not force and get_kronos_forecast_by_len(conn, symbol, pred_len) is not None:
                continue
            if rows is None:
                rows = get_price_history(conn, symbol)
            if len(rows) < _MIN_PRICE_ROWS:
                logger.warning(
                    'Skipping %s: %d rows (need %d)',
                    symbol, len(rows), _MIN_PRICE_ROWS,
                )
                break  # no point trying other pred_lens for this symbol
            result = forecast(rows, pred_len=pred_len)
            if result is None:
                logger.warning('Kronos returned None for %s pred_len=%d', symbol, pred_len)
                continue
            upsert_kronos_forecast(conn, symbol, result)
        yield (done, total, symbol)
