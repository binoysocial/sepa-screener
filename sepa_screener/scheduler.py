import os
import csv
import json
import time
import logging
from datetime import date
from pathlib import Path

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger
import pytz

from sepa_screener.data.db import (
    init_db, upsert_stock, upsert_score, upsert_fundamentals,
    log_run_start, log_run_complete, get_fundamentals,
)
from sepa_screener.data.nse import get_nifty500_symbols, symbols_to_yf
from sepa_screener.data.fetcher import (
    fetch_prices, compute_price_indicators, compute_rs_ranks, fetch_fundamentals,
)
from sepa_screener.engine.trend_template import check_trend_template
from sepa_screener.engine.vcp import detect_vcp
from sepa_screener.engine.fundamentals import compute_fundamentals
from sepa_screener.engine.regime import classify_regime
from sepa_screener.engine.scoring import score_stock

logging.basicConfig(
    filename='scheduler.log',
    level=logging.INFO,
    format='%(asctime)s %(levelname)s %(message)s',
)
logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).parent / 'sepa.db'
CATEGORIES_CSV = Path(__file__).parent / 'data' / 'company_categories.csv'
IST = pytz.timezone('Asia/Kolkata')


def _load_categories() -> dict[str, str]:
    """Load symbol->category from CSV. Defaults to 'B' if not found."""
    categories = {}
    if CATEGORIES_CSV.exists():
        with open(CATEGORIES_CSV, newline='', encoding='utf-8') as f:
            for row in csv.DictReader(f):
                sym = row.get('symbol', '').strip()
                cat = row.get('category', 'B').strip()
                if sym:
                    categories[sym] = cat
    return categories


def _count_highs_lows(price_dict: dict) -> tuple[int, int]:
    """Count stocks at 52-week highs and lows across universe."""
    new_highs = 0
    new_lows = 0
    for sym, df in price_dict.items():
        if len(df) < 252:
            continue
        last_close = df['Close'].iloc[-1]
        high_52w = df['Close'].iloc[-252:].max()
        low_52w = df['Close'].iloc[-252:].min()
        if last_close >= high_52w * 0.98:
            new_highs += 1
        if last_close <= low_52w * 1.02:
            new_lows += 1
    return new_highs, new_lows


def run_pipeline():
    """Full SEPA screening pipeline. Called daily by scheduler."""
    conn = init_db(str(DB_PATH))
    run_id = log_run_start(conn)
    today = date.today().strftime('%Y-%m-%d')
    errors = []
    processed = 0

    logger.info(f"Pipeline start — run_id={run_id}, date={today}")

    # 1. Fetch Nifty 500 symbol list
    symbols_info = get_nifty500_symbols()
    if not symbols_info:
        logger.error("Failed to fetch Nifty 500 list. Aborting.")
        log_run_complete(conn, run_id, 0, ['FETCH_NIFTY500_FAILED'])
        conn.close()
        raise RuntimeError('Failed to fetch Nifty 500 symbol list')

    nse_symbols = [s['symbol'] for s in symbols_info]
    yf_symbols = symbols_to_yf(nse_symbols)
    categories = _load_categories()

    # Upsert stock metadata
    for info in symbols_info:
        category = categories.get(info['symbol'], 'B')
        is_manual = info['symbol'] in categories
        upsert_stock(conn, info['symbol'], info['name'], info['sector'],
                     info['industry_group'], category if is_manual else 'B*')

    logger.info(f"Loaded {len(nse_symbols)} symbols")

    # 2. Batch price download
    logger.info("Downloading price data via yfinance...")
    price_dict = fetch_prices(yf_symbols)
    logger.info(f"Price data fetched for {len(price_dict)} symbols")

    # 3. Compute RS Ranks across universe
    rs_ranks = compute_rs_ranks(price_dict)

    # 4. Compute market regime (Nifty 50 index)
    index_data = fetch_prices(['^NSEI'])
    new_highs, new_lows = _count_highs_lows(price_dict)
    if '^NSEI' in index_data:
        regime_result = classify_regime(index_data['^NSEI'], new_highs, new_lows)
    else:
        regime_result = {'regime': 'Correction', 'points': 5, 'above_ma200': True, 'pct_below_high': 10.0}
        logger.warning("Could not fetch Nifty 50 index; defaulting regime to Correction")

    logger.info(f"Market regime: {regime_result['regime']}")

    # 5. Fetch fundamentals + score each stock
    for nse_sym, info in zip(nse_symbols, symbols_info):
        yf_sym = f"{nse_sym}.NS"
        try:
            price_df = price_dict.get(yf_sym)
            if price_df is None or len(price_df) < 100:
                errors.append(nse_sym)
                logger.warning(f"{nse_sym}: insufficient price data, skipping")
                continue

            price_df = compute_price_indicators(price_df)
            rs_rank = rs_ranks.get(yf_sym, 0.0)

            # Store price data to price_cache for chart rendering
            price_records = [
                (nse_sym, str(idx.date()), float(r['Open']), float(r['High']),
                 float(r['Low']), float(r['Close']), int(r['Volume']))
                for idx, r in price_df.iterrows()
            ]
            conn.executemany(
                "INSERT OR REPLACE INTO price_cache VALUES (?,?,?,?,?,?,?)",
                price_records
            )
            conn.commit()

            # Trend Template
            trend_result = check_trend_template(price_df, rs_rank)

            # VCP
            vcp_result = detect_vcp(price_df)

            # Fundamentals (cached if fetched today)
            cached_fund = get_fundamentals(conn, nse_sym)
            if cached_fund is None:
                raw_fund = fetch_fundamentals(nse_sym)
                if raw_fund:
                    upsert_fundamentals(conn, nse_sym, raw_fund)
                    fund_data = raw_fund
                else:
                    fund_data = {'eps': [None]*6, 'revenue': [None]*6,
                                 'margin': [None]*6, 'quality_flags': 0}
                time.sleep(2)  # rate limit screener.in
            else:
                fund_data = cached_fund
                fund_data.setdefault('quality_flags', 0)

            fund_result = compute_fundamentals(fund_data)

            # Company category
            category = categories.get(nse_sym, 'B')

            # Composite score
            score_result = score_stock(
                symbol=nse_sym,
                trend_result=trend_result,
                vcp_result=vcp_result,
                fund_result=fund_result,
                company_category=category,
                industry_group_rank=None,
                regime_result=regime_result,
                rs_rank=rs_rank,
            )

            record = {
                'symbol': nse_sym,
                'date': today,
                **score_result,
                'trend_template_count': trend_result['criteria_met'],
                'vcp_contractions': vcp_result['contraction_count'],
                'vcp_confidence': vcp_result['confidence'],
                'code33_quarters': fund_result['code33_quarters'],
                'eps_surprise_pct': fund_result['eps_surprise_pct'],
                'quality_flags': fund_result['quality_flags'],
                'data_missing': 0,
                'criteria_json': json.dumps(trend_result['criteria']),
            }
            upsert_score(conn, record)
            processed += 1

            if processed % 50 == 0:
                logger.info(f"Scored {processed}/{len(nse_symbols)} stocks")

        except Exception as e:
            logger.error(f"{nse_sym}: unexpected error — {e}")
            errors.append(nse_sym)

    log_run_complete(conn, run_id, processed, errors)
    logger.info(f"Pipeline complete — {processed} scored, {len(errors)} errors")
    conn.close()


def start_scheduler():
    """Start APScheduler to run pipeline daily at 4 PM IST."""
    scheduler = BackgroundScheduler(timezone=IST)
    scheduler.add_job(
        run_pipeline,
        trigger=CronTrigger(hour=16, minute=0, timezone=IST),
        id='sepa_daily',
        replace_existing=True,
    )
    scheduler.start()
    logger.info("Scheduler started — pipeline runs daily at 16:00 IST")
    return scheduler
