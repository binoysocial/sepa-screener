import sys
import logging
import threading
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

KRONOS_DIR = Path(__file__).parent.parent.parent / "third_party" / "kronos"
_DEFAULT_MODEL = "NeoQuasar/Kronos-mini"
_DEFAULT_TOKENIZER = "NeoQuasar/Kronos-Tokenizer-2k"
DEFAULT_PRED_LEN = 20

_predictor = None
_lock = threading.Lock()


def _load_predictor():
    global _predictor
    if _predictor is not None:
        return _predictor
    with _lock:
        if _predictor is not None:
            return _predictor
        if not KRONOS_DIR.exists():
            raise RuntimeError(
                f"Kronos not found at {KRONOS_DIR}. "
                "Run: git clone https://github.com/shiyu-coder/Kronos third_party/kronos"
            )
        if str(KRONOS_DIR) not in sys.path:
            sys.path.append(str(KRONOS_DIR))
        try:
            from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: PLC0415
            tokenizer = KronosTokenizer.from_pretrained(_DEFAULT_TOKENIZER)
            model = Kronos.from_pretrained(_DEFAULT_MODEL)
            _predictor = KronosPredictor(model, tokenizer, max_context=2048)
            logger.info("Kronos-mini predictor loaded")
            return _predictor
        except Exception as exc:
            raise RuntimeError(f"Failed to load Kronos model: {exc}") from exc


def forecast(
    price_rows: list[dict],
    pred_len: int = DEFAULT_PRED_LEN,
) -> Optional[dict]:
    """
    Run Kronos-mini forecast on historical OHLCV rows.

    Args:
        price_rows: list of dicts from get_price_history() — keys: date, open, high, low, close, volume
        pred_len: trading days to forecast (default 20 ≈ 1 month)

    Returns:
        dict with keys:
            forecast_df       — DataFrame of forecasted OHLCV, indexed by future dates
            expected_return_pct — float, (last_forecast_close / last_hist_close - 1) * 100
            direction         — 'UP' or 'DOWN'
            pred_len          — int
            last_close        — float, last historical close price
        or None on any failure.
    """
    if not price_rows:
        return None

    try:
        predictor = _load_predictor()
    except RuntimeError as exc:
        logger.warning("Kronos unavailable: %s", exc)
        return None

    df = pd.DataFrame(price_rows)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)

    required = ['open', 'high', 'low', 'close']
    if not all(c in df.columns for c in required):
        logger.warning("price_rows missing required OHLCV columns")
        return None

    if 'volume' not in df.columns:
        df['volume'] = 0

    last_date = df['date'].iloc[-1]
    y_timestamps = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=pred_len
    )

    x_df = df[['open', 'high', 'low', 'close', 'volume']].copy()
    x_timestamps = df['date']

    try:
        forecast_df = predictor.predict(
            df=x_df,
            x_timestamp=x_timestamps,
            y_timestamp=pd.Series(y_timestamps),
            pred_len=pred_len,
            T=1.0,
            top_p=0.9,
            sample_count=3,
        )
        last_close = float(df['close'].iloc[-1])
        pred_close = float(forecast_df['close'].iloc[-1])
        expected_return_pct = round((pred_close / last_close - 1) * 100, 2)
    except Exception as exc:
        logger.error("Kronos predict() failed: %s", exc)
        return None

    return {
        'forecast_df': forecast_df,
        'expected_return_pct': expected_return_pct,
        'direction': 'UP' if expected_return_pct > 0 else 'DOWN',
        'pred_len': pred_len,
        'last_close': last_close,
    }
