import pandas as pd
import numpy as np
from scipy.signal import find_peaks


def detect_vcp(df: pd.DataFrame) -> dict:
    """
    df: OHLCV DataFrame with 'High', 'Low', 'Volume' columns, DatetimeIndex.
    Uses last 126 rows (≈6 months). Returns heuristic VCP detection.

    Returns:
        {
            'contraction_count': int,   # 0-4 successive amplitude contractions
            'confidence': str,          # 'LOW' | 'MED' | 'HIGH'
            'swings': list[dict],       # amplitude and avg_volume per swing
        }
    """
    data = df.tail(126).copy()
    if len(data) < 20:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    highs = data['High'].values
    lows = data['Low'].values
    volumes = data['Volume'].values
    n = len(highs)

    # Find local peaks and troughs with relaxed thresholds
    peak_idxs, _ = find_peaks(highs, distance=2, prominence=highs.std() * 0.08)
    trough_idxs, _ = find_peaks(-lows, distance=2, prominence=lows.std() * 0.08)

    if len(peak_idxs) < 1 or len(trough_idxs) < 1:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    # Build swing list: pair each peak with the next trough and vice versa
    swings = []

    # Create interleaved list of all extrema
    all_extrema = sorted([(idx, 'peak', highs[idx]) for idx in peak_idxs] +
                         [(idx, 'trough', lows[idx]) for idx in trough_idxs])

    if len(all_extrema) < 2:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    # Calculate amplitude for each swing between consecutive alternating extrema
    for i in range(len(all_extrema) - 1):
        idx1, type1, val1 = all_extrema[i]
        idx2, type2, val2 = all_extrema[i + 1]

        # Only count peak-to-trough or trough-to-peak transitions
        if type1 != type2:
            amplitude = abs((val1 - val2) / val2 * 100) if val2 > 0 else 0

            start = min(idx1, idx2)
            end = max(idx1, idx2) + 1
            avg_vol = float(volumes[start:end].mean()) if end > start else float(volumes[idx1])
            swings.append({'amplitude': amplitude, 'avg_volume': avg_vol})

    # If we have too many swings, keep only those with consistent alternation
    # Filter to only consider significant swings
    if len(swings) > 4:
        # Keep first 4 swings
        swings = swings[:4]

    if len(swings) < 2:
        return {'contraction_count': 0, 'confidence': 'LOW', 'swings': []}

    contractions = 0
    volume_contracting = True
    for i in range(1, len(swings)):
        # Lower threshold: check if amplitude is smaller (< 0.95 means any decrease)
        if swings[i]['amplitude'] < swings[i - 1]['amplitude'] * 0.95:
            contractions += 1
        if swings[i]['avg_volume'] >= swings[i - 1]['avg_volume']:
            volume_contracting = False

    if contractions >= 3 and volume_contracting:
        confidence = 'HIGH'
    elif contractions >= 2:
        confidence = 'MED'
    elif contractions >= 1:
        confidence = 'LOW'
    else:
        confidence = 'LOW'
        contractions = 0

    return {
        'contraction_count': contractions,
        'confidence': confidence,
        'swings': swings,
    }
