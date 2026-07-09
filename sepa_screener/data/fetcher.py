import time
import logging
import requests
from io import StringIO
from typing import Optional
from bs4 import BeautifulSoup

import yfinance as yf
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

SCREENER_BASE = "https://www.screener.in/company/{symbol}/"
SCREENER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept": "text/html,application/xhtml+xml",
    "Accept-Language": "en-US,en;q=0.9",
}


def fetch_prices(yf_symbols: list[str], period: str = "2y") -> dict[str, pd.DataFrame]:
    """
    Batch-download OHLCV for all symbols. Returns dict of symbol -> DataFrame.
    Symbol format: ['TCS.NS', 'RELIANCE.NS', ...]
    """
    if not yf_symbols:
        return {}

    try:
        raw = yf.download(
            tickers=yf_symbols,
            period=period,
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            progress=False,
            threads=True,
        )
    except Exception as e:
        logger.error(f"yfinance batch download failed: {e}")
        return {}

    result = {}
    if len(yf_symbols) == 1:
        sym = yf_symbols[0]
        if not raw.empty:
            df = raw.copy()
            # Flatten MultiIndex columns produced by newer yfinance versions
            if isinstance(df.columns, pd.MultiIndex):
                df = df[sym] if sym in df.columns.get_level_values(0) else df
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.droplevel(0)
            result[sym] = df
    else:
        for sym in yf_symbols:
            try:
                df = raw[sym].dropna(how='all')
                if not df.empty and len(df) >= 50:
                    result[sym] = df
            except (KeyError, TypeError):
                logger.warning(f"No price data for {sym}")

    return result


def compute_price_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add MA columns and ATR to a price DataFrame."""
    df = df.copy()
    df['ma50'] = df['Close'].rolling(50).mean()
    df['ma150'] = df['Close'].rolling(150).mean()
    df['ma200'] = df['Close'].rolling(200).mean()
    df['vol_ma50'] = df['Volume'].rolling(50).mean()

    high_low = df['High'] - df['Low']
    high_close = (df['High'] - df['Close'].shift()).abs()
    low_close = (df['Low'] - df['Close'].shift()).abs()
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    df['atr14'] = tr.rolling(14).mean()
    return df


RS_WINDOWS = [(63, 0.4), (126, 0.2), (189, 0.2), (252, 0.2)]


def weighted_rs_return(close: pd.Series) -> Optional[float]:
    """
    IBD-style weighted relative-strength return (%):
    0.4·3m + 0.2·6m + 0.2·9m + 0.2·12m, weights renormalized over the
    windows the series actually covers. None if fewer than 127 rows.
    """
    if len(close) < 127:
        return None
    score, total_w = 0.0, 0.0
    for window, weight in RS_WINDOWS:
        if len(close) > window:
            ret = (close.iloc[-1] / close.iloc[-window - 1] - 1) * 100
            score += weight * ret
            total_w += weight
    return score / total_w if total_w else None


def compute_rs_ranks(price_dict: dict[str, pd.DataFrame]) -> dict[str, float]:
    """
    Weighted-return percentile rank for each symbol across the universe.
    Returns dict of yf_symbol -> percentile rank (0-100).
    """
    returns = {}
    for sym, df in price_dict.items():
        ret = weighted_rs_return(df['Close'])
        if ret is not None:
            returns[sym] = ret

    if not returns:
        return {}

    series = pd.Series(returns)
    ranks = series.rank(pct=True) * 100
    return ranks.to_dict()


def fetch_fundamentals(nse_symbol: str) -> Optional[dict]:
    """
    Scrape quarterly EPS, revenue, margin from screener.in.
    Falls back to yfinance .info if screener.in is blocked.
    Returns dict with keys: eps, revenue, margin, roe, debt_equity, quality_flags
    Returns None if all sources fail.
    """
    result = _scrape_screener(nse_symbol)
    if result is None:
        logger.warning(f"{nse_symbol}: screener.in failed, trying yfinance fallback")
        result = _fetch_yf_fundamentals(nse_symbol)
    return result


def _scrape_screener(nse_symbol: str) -> Optional[dict]:
    url = SCREENER_BASE.format(symbol=nse_symbol)
    try:
        resp = requests.get(url, headers=SCREENER_HEADERS, timeout=20)
        resp.raise_for_status()
        return _parse_screener_html(resp.text)
    except Exception as e:
        logger.warning(f"screener.in scrape failed for {nse_symbol}: {e}")
        return None


def _parse_screener_html(html: str) -> Optional[dict]:
    soup = BeautifulSoup(html, 'html.parser')

    quarters_section = soup.find('section', {'id': 'quarters'})
    if quarters_section is None:
        return None

    table = quarters_section.find('table')
    if table is None:
        return None

    rows = table.find_all('tr')
    if not rows:
        return None

    def _parse_row(row_label: str) -> list[Optional[float]]:
        for row in rows:
            cells = row.find_all('td')
            if not cells:
                continue
            label = cells[0].get_text(strip=True).replace('+', '').strip()
            if label.lower() == row_label.lower():
                values = []
                # screener.in lists quarters oldest -> newest; take the
                # newest 6 and reverse so index 0 = most recent quarter
                for cell in cells[1:][-6:]:
                    text = cell.get_text(strip=True).replace(',', '').replace('%', '')
                    try:
                        values.append(float(text))
                    except ValueError:
                        values.append(None)
                values.reverse()
                while len(values) < 6:
                    values.append(None)
                return values[:6]
        return [None] * 6

    sales = _parse_row('Sales')
    net_profit = _parse_row('Net Profit')
    eps = _parse_row('EPS in Rs')

    margin = []
    for s, p in zip(sales, net_profit):
        if s is not None and p is not None and s != 0:
            margin.append(round(p / s * 100, 2))
        else:
            margin.append(None)

    quality_flags = _compute_quality_flags(soup, sales, net_profit)

    return {
        'eps': eps,
        'revenue': sales,
        'margin': margin,
        'roe': None,
        'debt_equity': None,
        'quality_flags': quality_flags,
    }


def _compute_quality_flags(soup: BeautifulSoup, sales: list, net_profit: list) -> int:
    """Count automatable earnings quality red flags from scraped data."""
    flags = 0

    # Flag: OPM declining
    opm_section = soup.find('section', {'id': 'quarters'})
    if opm_section:
        rows = opm_section.find_all('tr') if opm_section else []
        for row in rows:
            cells = row.find_all('td')
            if cells and 'OPM' in cells[0].get_text():
                opms = []
                for cell in cells[1:][-4:]:   # newest 4, chronological
                    try:
                        opms.append(float(cell.get_text(strip=True).replace('%', '')))
                    except ValueError:
                        pass
                opms.reverse()               # index 0 = most recent
                if len(opms) >= 3 and opms[0] < opms[1] < opms[2]:
                    flags += 1
                break

    # Flag: net profit margin declining while revenue growing
    if (len(sales) >= 3 and len(net_profit) >= 3 and
            all(v is not None for v in sales[:3] + net_profit[:3])):
        rev_growing = sales[0] > sales[2]
        margins = [p / s * 100 if s else 0 for p, s in zip(net_profit[:3], sales[:3])]
        margin_declining = margins[0] < margins[2]
        if rev_growing and margin_declining:
            flags += 1

    return flags


def _fetch_yf_fundamentals(nse_symbol: str) -> Optional[dict]:
    """Fallback: pull basic fundamentals from yfinance .info."""
    try:
        ticker = yf.Ticker(f"{nse_symbol}.NS")
        info = ticker.info
        eps_trailing = info.get('trailingEps')
        roe = info.get('returnOnEquity')
        if roe is not None:
            roe = roe * 100
        debt_equity = info.get('debtToEquity')

        return {
            'eps': [eps_trailing] + [None] * 5,
            'revenue': [None] * 6,
            'margin': [None] * 6,
            'roe': roe,
            'debt_equity': debt_equity,
            'quality_flags': 0,
        }
    except Exception as e:
        logger.error(f"yfinance fundamentals failed for {nse_symbol}: {e}")
        return None
