import pandas as pd
import numpy as np


def classify_regime(index_df: pd.DataFrame, new_highs: int, new_lows: int) -> dict:
    """
    index_df: Nifty 50 OHLCV DataFrame, DatetimeIndex, 'Close' column, ≥200 rows.
    new_highs: count of Nifty 500 stocks at 52-week highs today.
    new_lows: count of Nifty 500 stocks at 52-week lows today.

    Returns:
        {
            'regime': str,          # 'Bull' | 'Late-Stage Bull' | 'Correction' | 'Bear'
            'points': int,          # 0 | 5 | 10 | 15
            'above_ma200': bool,
            'pct_below_high': float,
        }
    """
    close = index_df['Close']
    ma200 = close.rolling(200).mean()

    current_price = float(close.iloc[-1])
    current_ma200 = float(ma200.iloc[-1]) if not pd.isna(ma200.iloc[-1]) else current_price
    high_52w = float(close.iloc[-252:].max()) if len(close) >= 252 else float(close.max())

    above_ma200 = current_price > current_ma200
    pct_below_high = (high_52w - current_price) / high_52w * 100 if high_52w > 0 else 0

    highs_dominate = new_highs > new_lows
    breadth_strong = new_highs > 50

    if above_ma200 and highs_dominate and breadth_strong and pct_below_high < 5:
        regime = 'Bull'
        points = 15
    elif above_ma200 and highs_dominate and pct_below_high < 10:
        regime = 'Late-Stage Bull'
        points = 10
    elif above_ma200 and pct_below_high <= 15:
        regime = 'Correction'
        points = 5
    else:
        regime = 'Bear'
        points = 0

    return {
        'regime': regime,
        'points': points,
        'above_ma200': above_ma200,
        'pct_below_high': round(pct_below_high, 2),
    }
