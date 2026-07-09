import numpy as np
import pandas as pd

from sepa_screener.data.fetcher import weighted_rs_return, compute_rs_ranks


def _series(daily_pct: float, n: int = 300) -> pd.Series:
    return pd.Series(100.0 * (1 + daily_pct) ** np.arange(n))


def test_weighted_return_favors_recent_strength():
    # Stock A: flat for 300 days then nothing special
    flat = pd.Series([100.0] * 300)
    # Stock B: flat then +50% in last 63 days
    vals = [100.0] * 237 + list(np.linspace(100, 150, 63))
    recent = pd.Series(vals)
    assert weighted_rs_return(recent) > weighted_rs_return(flat)


def test_weighted_return_none_when_too_short():
    assert weighted_rs_return(pd.Series([100.0] * 100)) is None


def test_weighted_return_renormalizes_missing_windows():
    # 150 rows: only 63d and 126d windows available; result finite
    s = _series(0.001, n=150)
    r = weighted_rs_return(s)
    assert r is not None and r > 0


def test_compute_rs_ranks_orders_universe():
    strong = pd.DataFrame({'Close': _series(0.002).values})
    weak = pd.DataFrame({'Close': _series(-0.001).values})
    ranks = compute_rs_ranks({'A.NS': strong, 'B.NS': weak})
    assert ranks['A.NS'] > ranks['B.NS']
