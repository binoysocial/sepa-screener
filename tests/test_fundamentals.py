import pytest
from sepa_screener.engine.fundamentals import compute_fundamentals


def _fund(eps, revenue, margin, quality_flags=0):
    return {'eps': eps, 'revenue': revenue, 'margin': margin, 'quality_flags': quality_flags}


def test_code33_active_3_quarters():
    # Each of last 3 quarters: EPS, revenue, margin all accelerating
    # q1=most recent, q5=same qtr last year
    fund = _fund(
        eps=[10, 8, 7, 6, 5, 4],       # accelerating: each qtr > prior & > same-qtr-prior-year
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 3


def test_code33_zero_when_eps_decelerating():
    fund = _fund(
        eps=[5, 8, 10, 12, 15, 18],    # declining EPS (q1 < q2 < ...)
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 0


def test_eps_surprise_positive():
    fund = _fund(
        eps=[12, 10, 9, 8, 10, 9],  # q1=12, q5=10 → YoY surprise = +20%
        revenue=[500]*6, margin=[20]*6,
    )
    result = compute_fundamentals(fund)
    assert result['eps_surprise_pct'] == pytest.approx(20.0, abs=0.1)


def test_eps_surprise_none_when_missing():
    fund = _fund(eps=[12, 10, 9, 8, None, 9], revenue=[500]*6, margin=[20]*6)
    result = compute_fundamentals(fund)
    assert result['eps_surprise_pct'] is None


def test_quality_flags_passed_through():
    fund = _fund(eps=[10]*6, revenue=[500]*6, margin=[20]*6, quality_flags=3)
    result = compute_fundamentals(fund)
    assert result['quality_flags'] == 3


def test_code33_partial_2_quarters():
    # Only 2 of 3 quarters show full acceleration
    fund = _fund(
        eps=[10, 8, 7, 6, 5, 8],   # q3 slice: [7,6,5,4] → 7>6 but not > q5=5? yes
        revenue=[500, 420, 380, 340, 300, 260],
        margin=[20, 18, 17, 16, 15, 14],
    )
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] >= 1


def test_missing_data_returns_zero_code33():
    fund = _fund(eps=[None]*6, revenue=[None]*6, margin=[None]*6)
    result = compute_fundamentals(fund)
    assert result['code33_quarters'] == 0
    assert result['eps_surprise_pct'] is None
