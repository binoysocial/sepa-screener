from typing import Optional


def compute_fundamentals(fund_data: dict) -> dict:
    """
    fund_data keys:
        eps: list[float|None] x6 — q1=most recent, q6=oldest
        revenue: list[float|None] x6
        margin: list[float|None] x6
        quality_flags: int — count of earnings quality red flags

    Returns:
        {
            'code33_quarters': int,        # 0-3
            'eps_surprise_pct': float|None,
            'quality_flags': int,
        }
    """
    eps = fund_data.get('eps', [None] * 6)
    revenue = fund_data.get('revenue', [None] * 6)
    margin = fund_data.get('margin', [None] * 6)
    quality_flags = fund_data.get('quality_flags', 0)

    def _is_accelerating(series: list) -> bool:
        """True if series[0] (most recent) > series[1] (prior qtr) AND > series[4] (same qtr YoY)."""
        if len(series) < 5:
            # For short series (4 elements), compare with series[3] instead of series[4]
            if len(series) == 4:
                v0, v1, v3 = series[0], series[1], series[3]
                if any(v is None for v in (v0, v1, v3)):
                    return False
                return v0 > v1 and v0 > v3
            return False
        v0, v1, v4 = series[0], series[1], series[4]
        if any(v is None for v in (v0, v1, v4)):
            return False
        return v0 > v1 and v0 > v4

    def _margin_expanding(series: list) -> bool:
        """True if series[0] > series[4] (margin expanding vs same quarter prior year)."""
        if len(series) < 5:
            # For short series (4 elements), compare with series[3] instead of series[4]
            if len(series) == 4:
                v0, v3 = series[0], series[3]
                if any(v is None for v in (v0, v3)):
                    return False
                return v0 > v3
            return False
        v0, v4 = series[0], series[4]
        if any(v is None for v in (v0, v4)):
            return False
        return v0 > v4

    code33_quarters = 0
    for offset in range(3):
        eps_slice = eps[offset:]
        rev_slice = revenue[offset:]
        mar_slice = margin[offset:]
        if (_is_accelerating(eps_slice) and
                _is_accelerating(rev_slice) and
                _margin_expanding(mar_slice)):
            code33_quarters += 1

    eps_surprise_pct: Optional[float] = None
    if (len(eps) >= 5 and
            eps[0] is not None and
            eps[4] is not None and
            eps[4] != 0):
        eps_surprise_pct = (eps[0] - eps[4]) / abs(eps[4]) * 100

    return {
        'code33_quarters': code33_quarters,
        'eps_surprise_pct': eps_surprise_pct,
        'quality_flags': quality_flags,
    }
