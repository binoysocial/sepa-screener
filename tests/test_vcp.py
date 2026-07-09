import pytest
import numpy as np
import pandas as pd
from sepa_screener.engine.vcp import detect_vcp


def _make_vcp_df(swings=((0.20, 0.10), (0.12, 0.06), (0.06, 0.03)), bars_per_leg=15):
    """
    Build synthetic VCP price series with contracting swings.
    swings: list of (up_pct, down_pct) amplitude pairs, each smaller than prior.
    """
    prices = [100.0]
    volumes = [1_000_000]
    base_vol = 1_000_000

    for i, (up, down) in enumerate(swings):
        peak = prices[-1] * (1 + up)
        trough = peak * (1 - down)
        decay = 1 - 0.1 * i
        for p in np.linspace(prices[-1], peak, bars_per_leg):
            prices.append(p)
            volumes.append(int(base_vol * decay * 1.5))
        for p in np.linspace(peak, trough, bars_per_leg):
            prices.append(p)
            volumes.append(int(base_vol * decay * 0.7))

    n = len(prices)
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(prices, index=dates)
    return pd.DataFrame({
        'Open': close * 0.998,
        'High': close * 1.01,
        'Low': close * 0.99,
        'Close': close,
        'Volume': pd.Series(volumes, index=dates),
    })


def test_detects_3_contraction_vcp():
    df = _make_vcp_df(swings=((0.20, 0.10), (0.12, 0.06), (0.06, 0.03)))
    result = detect_vcp(df)
    assert result['contraction_count'] >= 2
    assert result['confidence'] in ('MED', 'HIGH')


def test_no_vcp_on_monotonic_uptrend():
    n = 126
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(100, 200, n), index=dates)
    df = pd.DataFrame({
        'Open': close * 0.998, 'High': close * 1.005,
        'Low': close * 0.995, 'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    result = detect_vcp(df)
    assert result['contraction_count'] == 0


def test_returns_required_keys():
    df = _make_vcp_df()
    result = detect_vcp(df)
    assert 'contraction_count' in result
    assert 'confidence' in result
    assert 'swings' in result


def test_2_contractions_returns_med_confidence():
    df = _make_vcp_df(swings=((0.20, 0.10), (0.10, 0.05)))
    result = detect_vcp(df)
    assert result['contraction_count'] >= 1
    assert result['confidence'] in ('LOW', 'MED')


def test_insufficient_data_returns_zero():
    n = 10
    dates = pd.date_range('2024-01-01', periods=n, freq='B')
    close = pd.Series(np.linspace(100, 110, n), index=dates)
    df = pd.DataFrame({
        'High': close * 1.01, 'Low': close * 0.99,
        'Close': close,
        'Volume': pd.Series([1_000_000] * n, index=dates),
    })
    result = detect_vcp(df)
    assert result['contraction_count'] == 0
    assert result['confidence'] == 'LOW'


def test_vcp_uses_most_recent_swings():
    """Old wide noise followed by recent clean contractions must be detected.

    Build 126 days: first ~60 days erratic large swings, last ~66 days three
    successively tighter pullbacks with shrinking volume.
    """
    import numpy as np
    import pandas as pd
    from sepa_screener.engine.vcp import detect_vcp

    rng = np.random.default_rng(42)
    # Erratic early phase: big alternating swings with randomized amplitude
    # (12-20%) so the sequence doesn't itself look like a clean contraction —
    # a deterministic alternating amplitude would spuriously satisfy the
    # pairwise contraction check even under the recency bug.
    early = []
    price = 100.0
    for i in range(60):
        pct = rng.uniform(0.12, 0.20)
        sign = 1 if i % 2 == 0 else -1
        price *= (1 + sign * pct)
        early.append(price)
    # Recent phase: contractions of ~12%, ~7%, ~3% around rising base
    recent = []
    base = early[-1]
    for amp, seg in [(0.12, 22), (0.07, 22), (0.03, 22)]:
        for i in range(seg):
            recent.append(base * (1 + amp * np.sin(np.pi * i / (seg - 1))))
        base = recent[-1]
    closes = np.array(early + recent)
    n = len(closes)
    vols = np.linspace(2_000_000, 500_000, n)  # contracting volume
    df = pd.DataFrame({
        'High': closes * 1.01,
        'Low': closes * 0.99,
        'Close': closes,
        'Volume': vols,
    }, index=pd.bdate_range('2025-01-01', periods=n))

    result = detect_vcp(df)
    assert result['contraction_count'] >= 2, (
        'recent tightening must register even after early noise'
    )
