import requests
import csv
import io
import logging
from typing import Optional

NSE_NIFTY500_URL = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
)
NSE_ALL_EQUITY_URL = (
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"
)
NSE_HEADERS = {
    "User-Agent": "Mozilla/5.0",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nseindia.com/",
}

logger = logging.getLogger(__name__)


def get_nifty500_symbols() -> list[dict]:
    """
    Returns list of dicts: {symbol, name, sector, industry_group}
    Returns [] on any error.
    """
    try:
        resp = requests.get(NSE_NIFTY500_URL, headers=NSE_HEADERS, timeout=30)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        result = []
        for row in reader:
            symbol = row.get('Symbol', '').strip()
            name = row.get('Company Name', '').strip()
            sector = row.get('Industry', '').strip()
            if symbol:
                result.append({
                    'symbol': symbol,
                    'name': name,
                    'sector': sector,
                    'industry_group': sector,
                })
        return result
    except Exception as e:
        logger.error(f"Failed to fetch Nifty 500 list: {e}")
        return []


def get_all_nse_symbols() -> list[dict]:
    """
    Fetch all NSE-listed equity stocks (EQ series only).
    Returns list of dicts: {symbol, name, sector, industry_group}
    Returns [] on any error.
    """
    try:
        resp = requests.get(NSE_ALL_EQUITY_URL, headers=NSE_HEADERS, timeout=30)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        result = []
        for row in reader:
            # Strip spaces from keys (NSE CSV has ' SERIES' not 'SERIES')
            row = {k.strip(): v.strip() for k, v in row.items()}
            symbol = row.get('SYMBOL', '')
            name = row.get('NAME OF COMPANY', '')
            series = row.get('SERIES', '')
            if symbol and series == 'EQ':
                result.append({
                    'symbol': symbol,
                    'name': name,
                    'sector': 'Unknown',
                    'industry_group': 'Unknown',
                })
        return result
    except Exception as e:
        logger.error(f"Failed to fetch full NSE equity list: {e}")
        return []


def symbols_to_yf(symbols: list[str]) -> list[str]:
    """Convert NSE symbols to yfinance format: TCS -> TCS.NS"""
    return [f"{s}.NS" for s in symbols]
