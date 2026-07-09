import pytest
from sepa_screener.engine.scoring import score_stock, signal_from_score


def _trend(met=8):
    criteria = {f'c{i}_x': i <= met for i in range(1, 9)}
    return {'criteria': criteria, 'criteria_met': met, 'passes': met == 8, 'error': None}

def _vcp(contractions=3, confidence='HIGH'):
    return {'contraction_count': contractions, 'confidence': confidence, 'swings': []}

def _fund(code33=4, surprise=12.0, flags=0):
    return {'code33_quarters': code33, 'eps_surprise_pct': surprise, 'quality_flags': flags}

def _regime(regime='Bull', points=15):
    return {'regime': regime, 'points': points, 'above_ma200': True, 'pct_below_high': 2.0}


def test_perfect_score_is_strong_buy():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] == 'STRONG BUY'
    assert result['total_score'] >= 85


def test_quality_flags_3_forces_avoid():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, flags=3),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] == 'AVOID'


def test_trend_template_7_caps_at_watchlist():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(7),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bull', 15),
        rs_rank=96.0,
    )
    assert result['signal'] in ('WATCHLIST', 'HOLD', 'AVOID')
    assert result['total_score'] <= 69


def test_bear_market_caps_at_watchlist():
    result = score_stock(
        symbol='TEST',
        trend_result=_trend(8),
        vcp_result=_vcp(3, 'HIGH'),
        fund_result=_fund(4, 15.0, 0),
        company_category='A',
        industry_group_rank=10,
        regime_result=_regime('Bear', 0),
        rs_rank=96.0,
    )
    assert result['total_score'] <= 69
    assert result['signal'] in ('WATCHLIST', 'HOLD', 'AVOID')


def test_score_returns_all_category_scores():
    result = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 50, _regime(), 75.0)
    for key in ('score_momentum', 'score_technical', 'score_fundamental',
                'score_company', 'score_regime', 'total_score', 'signal'):
        assert key in result


def test_signal_from_score_thresholds():
    assert signal_from_score(85) == 'STRONG BUY'
    assert signal_from_score(84) == 'BUY'
    assert signal_from_score(70) == 'BUY'
    assert signal_from_score(69) == 'WATCHLIST'
    assert signal_from_score(55) == 'WATCHLIST'
    assert signal_from_score(54) == 'HOLD'
    assert signal_from_score(40) == 'HOLD'
    assert signal_from_score(39) == 'AVOID'


def test_category_d_stock_lower_score():
    result_a = score_stock('TEST', _trend(), _vcp(), _fund(), 'A', 10, _regime(), 75.0)
    result_d = score_stock('TEST', _trend(), _vcp(), _fund(), 'D', 10, _regime(), 75.0)
    assert result_a['score_company'] > result_d['score_company']


def test_laggard_industry_penalizes_score():
    result_leader = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 10, _regime(), 75.0)
    result_laggard = score_stock('TEST', _trend(), _vcp(), _fund(), 'B', 150, _regime(), 75.0)
    assert result_leader['score_company'] > result_laggard['score_company']


def test_perfect_stock_scores_exactly_100():
    from sepa_screener.engine.scoring import score_stock
    result = score_stock(
        symbol='X',
        trend_result={'criteria_met': 8},
        vcp_result={'contraction_count': 3},
        fund_result={'code33_quarters': 3, 'eps_surprise_pct': 30.0,
                     'quality_flags': 0},
        company_category='A',
        industry_group_rank=None,
        regime_result={'regime': 'Bull', 'points': 15},
        rs_rank=97.0,
    )
    assert result['total_score'] == 100
    assert result['signal'] == 'STRONG BUY'
    assert result['score_technical'] == 25
    assert result['score_fundamental'] == 25


def test_code33_three_quarters_earns_full_base():
    from sepa_screener.engine.scoring import score_stock
    result = score_stock(
        symbol='X',
        trend_result={'criteria_met': 8},
        vcp_result={'contraction_count': 0},
        fund_result={'code33_quarters': 3, 'eps_surprise_pct': 0.0,
                     'quality_flags': 1},
        company_category='B',
        industry_group_rank=None,
        regime_result={'regime': 'Bull', 'points': 15},
        rs_rank=50.0,
    )
    assert result['score_fundamental'] == 15  # 15 base, no surprise, no clean bonus
