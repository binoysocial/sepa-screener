from typing import Optional


def signal_from_score(score: int) -> str:
    if score >= 85:
        return 'STRONG BUY'
    elif score >= 70:
        return 'BUY'
    elif score >= 55:
        return 'WATCHLIST'
    elif score >= 40:
        return 'HOLD'
    else:
        return 'AVOID'


def score_stock(
    symbol: str,
    trend_result: dict,
    vcp_result: dict,
    fund_result: dict,
    company_category: str,
    industry_group_rank: Optional[int],
    regime_result: dict,
    rs_rank: float,
) -> dict:
    """
    Assembles 5-category SEPA composite score (0-100) and assigns signal.

    Inputs: results from trend_template, vcp, fundamentals, regime engines.
    Returns: dict with total_score, signal, and per-category scores.
    """
    # Category 1: Momentum — 0-20 pts
    if rs_rank >= 95:
        momentum_pts = 20
    elif rs_rank >= 90:
        momentum_pts = 17
    elif rs_rank >= 80:
        momentum_pts = 14
    elif rs_rank >= 70:
        momentum_pts = 10
    elif rs_rank >= 60:
        momentum_pts = 5
    else:
        momentum_pts = 0

    # Category 2: Technical — 0-25 pts (TT 0-15 + VCP 0-10)
    criteria_met = trend_result.get('criteria_met', 0)
    if criteria_met == 8:
        tt_pts = 15
    elif criteria_met == 7:
        tt_pts = 9
    else:
        tt_pts = 0

    contractions = vcp_result.get('contraction_count', 0)
    if contractions >= 3:
        vcp_pts = 10
    elif contractions >= 2:
        vcp_pts = 6
    else:
        vcp_pts = 2

    if criteria_met < 8:
        vcp_pts = 0  # VCP bonus only valid when Trend Template passes

    technical_pts = tt_pts + vcp_pts

    # Category 3: Fundamental — 0-25 pts
    code33_q = fund_result.get('code33_quarters', 0)
    if code33_q >= 3:
        fund_pts = 15
    elif code33_q >= 2:
        fund_pts = 10
    elif code33_q >= 1:
        fund_pts = 5
    else:
        fund_pts = 0

    surprise = fund_result.get('eps_surprise_pct') or 0
    if surprise >= 10:
        fund_pts += 5
    elif surprise >= 5:
        fund_pts += 3

    quality_flags = fund_result.get('quality_flags', 0)
    if quality_flags == 0:
        fund_pts += 2
    elif quality_flags >= 3:
        fund_pts -= 10

    if code33_q == 3 and surprise >= 25:
        fund_pts += 3  # sustained triple-acceleration bonus

    fund_pts = max(0, min(25, fund_pts))

    # Category 4: Company quality — 0-15 pts
    cat_map = {'A': 15, 'B': 10, 'C': 6, 'D': 3}
    company_pts = cat_map.get(company_category, 10)

    if industry_group_rank is not None:
        if industry_group_rank <= 40:
            company_pts = min(15, company_pts + 3)
        elif industry_group_rank > 100:
            company_pts = max(0, company_pts - 5)

    company_pts = min(15, company_pts)

    # Category 5: Market regime — 0-15 pts
    regime_pts = regime_result.get('points', 0)

    total = momentum_pts + technical_pts + fund_pts + company_pts + regime_pts
    total = min(100, max(0, total))

    # Hard gates — override signal regardless of score
    if quality_flags >= 3:
        signal = 'AVOID'
    elif criteria_met < 8 or regime_result.get('regime') == 'Bear':
        total = min(total, 69)
        signal = signal_from_score(total)
    else:
        signal = signal_from_score(total)

    return {
        'total_score': total,
        'signal': signal,
        'score_momentum': momentum_pts,
        'score_technical': technical_pts,
        'score_fundamental': fund_pts,
        'score_company': company_pts,
        'score_regime': regime_pts,
    }
