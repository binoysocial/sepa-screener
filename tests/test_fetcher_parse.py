from sepa_screener.data.fetcher import _parse_screener_html


def _make_html(eps_cells: list[str], sales_cells: list[str],
               profit_cells: list[str], opm_cells: list[str]) -> str:
    def row(label, cells):
        tds = ''.join(f'<td>{c}</td>' for c in cells)
        return f'<tr><td>{label}</td>{tds}</tr>'
    return f"""
    <html><body>
    <section id="quarters"><table>
      <tr><th>Header</th>{''.join(f'<th>Q{i}</th>' for i in range(len(eps_cells)))}</tr>
      {row('Sales', sales_cells)}
      {row('OPM %', opm_cells)}
      {row('Net Profit', profit_cells)}
      {row('EPS in Rs', eps_cells)}
    </table></section>
    </body></html>
    """


def test_parse_takes_newest_six_quarters_most_recent_first():
    # 8 quarters, oldest -> newest left to right (like screener.in)
    eps = ['1', '2', '3', '4', '5', '6', '7', '8']          # newest = 8
    sales = ['100', '110', '120', '130', '140', '150', '160', '170']
    profit = ['10', '11', '12', '13', '14', '15', '16', '17']
    opm = ['20%'] * 8
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result is not None
    assert result['eps'] == [8.0, 7.0, 6.0, 5.0, 4.0, 3.0]      # newest first
    assert result['revenue'] == [170.0, 160.0, 150.0, 140.0, 130.0, 120.0]


def test_parse_short_table_pads_with_none():
    # Only 3 quarters listed (recent IPO)
    eps = ['1', '2', '3']
    sales = ['100', '110', '120']
    profit = ['10', '11', '12']
    opm = ['20%'] * 3
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['eps'] == [3.0, 2.0, 1.0, None, None, None]


def test_opm_declining_flag_uses_newest_quarters():
    # OPM improving in old quarters, declining in the newest 3 -> flag = 1
    eps = ['1'] * 8
    sales = ['100'] * 8
    profit = ['10'] * 8
    opm = ['10%', '11%', '12%', '13%', '25%', '24%', '23%', '22%']
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['quality_flags'] >= 1


def test_opm_healthy_no_flag():
    eps = ['1'] * 8
    sales = ['100'] * 8
    profit = ['10'] * 8
    opm = ['20%', '20%', '21%', '21%', '22%', '22%', '23%', '23%']
    result = _parse_screener_html(_make_html(eps, sales, profit, opm))
    assert result['quality_flags'] == 0
