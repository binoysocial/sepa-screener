import pandas as pd
import numpy as np
from scipy import stats


def check_trend_template(df: pd.DataFrame, rs_rank: float) -> dict:
    """
    df: OHLCV DataFrame with DatetimeIndex, 'Close' and 'Volume' columns, ≥252 rows.
    rs_rank: percentile rank 0-100 vs universe (weighted 3/6/9/12-month return rank).

    Returns:
        {
            'criteria': dict[str, bool],  # c1..c8
            'criteria_met': int,
            'passes': bool,
            'error': str | None,
        }
    """
    if len(df) < 200:
        return {'criteria': {}, 'criteria_met': 0, 'passes': False, 'error': 'insufficient_data'}

    close = df['Close']
    ma50 = close.rolling(50).mean()
    ma150 = close.rolling(150).mean()
    ma200 = close.rolling(200).mean()

    price = close.iloc[-1]
    ma50_now = ma50.iloc[-1]
    ma150_now = ma150.iloc[-1]
    ma200_now = ma200.iloc[-1]

    # Use available data for 52-week window (NSE returns ~249 days for 1y period)
    window = min(252, len(close))
    high_52w = close.iloc[-window:].max()
    low_52w = close.iloc[-window:].min()

    ma200_recent = ma200.dropna().iloc[-21:]
    if len(ma200_recent) >= 5:
        slope, *_ = stats.linregress(range(len(ma200_recent)), ma200_recent.values)
        ma200_rising = slope > 0
    else:
        ma200_rising = False

    criteria = {
        'c1_price_above_ma150_ma200': bool(price > ma150_now and price > ma200_now),
        'c2_ma150_above_ma200': bool(ma150_now > ma200_now),
        'c3_ma200_rising': bool(ma200_rising),
        'c4_ma50_above_ma150_ma200': bool(ma50_now > ma150_now and ma50_now > ma200_now),
        'c5_price_above_ma50': bool(price > ma50_now),
        'c6_price_130pct_52w_low': bool(price >= 1.30 * low_52w),
        'c7_price_75pct_52w_high': bool(price >= 0.75 * high_52w),
        'c8_rs_rank_above_70': bool(rs_rank >= 70),
    }

    criteria_met = sum(criteria.values())

    return {
        'criteria': criteria,
        'criteria_met': criteria_met,
        'passes': criteria_met == 8,
        'error': None,
    }
