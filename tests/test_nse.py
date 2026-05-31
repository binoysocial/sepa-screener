import pytest
from unittest.mock import patch, MagicMock
import pandas as pd
from sepa_screener.data.nse import get_nifty500_symbols, symbols_to_yf

SAMPLE_CSV = """Company Name,Industry,Symbol,Series,ISIN Code
Tata Consultancy Services,IT,TCS,EQ,INE467B01029
Reliance Industries,Oil & Gas,RELIANCE,EQ,INE002A01018
HDFC Bank,Banking,HDFCBANK,EQ,INE040A01034
"""

def test_symbols_to_yf_appends_ns():
    symbols = ['TCS', 'RELIANCE', 'HDFCBANK']
    result = symbols_to_yf(symbols)
    assert result == ['TCS.NS', 'RELIANCE.NS', 'HDFCBANK.NS']

def test_get_nifty500_returns_list_of_dicts():
    with patch('sepa_screener.data.nse.requests.get') as mock_get:
        mock_response = MagicMock()
        mock_response.text = SAMPLE_CSV
        mock_response.raise_for_status = MagicMock()
        mock_get.return_value = mock_response

        result = get_nifty500_symbols()

    assert isinstance(result, list)
    assert len(result) == 3
    assert result[0]['symbol'] == 'TCS'
    assert result[0]['name'] == 'Tata Consultancy Services'
    assert result[0]['sector'] == 'IT'

def test_get_nifty500_handles_http_error():
    with patch('sepa_screener.data.nse.requests.get') as mock_get:
        mock_get.side_effect = Exception("Network error")
        result = get_nifty500_symbols()
    assert result == []
