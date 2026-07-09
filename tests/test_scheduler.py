from unittest.mock import patch
import pytest


def test_run_pipeline_raises_when_nifty500_fetch_fails():
    from sepa_screener.scheduler import run_pipeline

    with patch('sepa_screener.scheduler.get_nifty500_symbols', return_value=[]), \
         patch('sepa_screener.scheduler.init_db') as mock_init_db, \
         patch('sepa_screener.scheduler.log_run_start', return_value=1), \
         patch('sepa_screener.scheduler.log_run_complete') as mock_complete:
        mock_conn = mock_init_db.return_value
        with pytest.raises(RuntimeError, match='Failed to fetch Nifty 500'):
            run_pipeline()
    mock_complete.assert_called_once_with(mock_conn, 1, 0, ['FETCH_NIFTY500_FAILED'])
    mock_conn.close.assert_called_once()
