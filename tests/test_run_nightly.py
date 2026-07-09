from unittest.mock import patch, MagicMock


def test_nightly_runs_pipeline_scan_upload(tmp_path):
    from scripts.run_nightly import main

    conn = MagicMock()
    with patch('scripts.run_nightly.run_pipeline') as pipeline, \
         patch('scripts.run_nightly.init_db', return_value=conn) as initdb, \
         patch('scripts.run_nightly.scan_nse500',
               return_value=iter([(1, 2, 'TCS'), (2, 2, 'INFY')])) as scan, \
         patch('scripts.run_nightly.upload_db') as upload:
        main([])
    pipeline.assert_called_once()
    scan.assert_called_once()
    assert scan.call_args.kwargs.get('force') is True
    upload.assert_called_once()


def test_nightly_skip_kronos_flag():
    conn = MagicMock()
    from scripts.run_nightly import main
    with patch('scripts.run_nightly.run_pipeline'), \
         patch('scripts.run_nightly.init_db', return_value=conn), \
         patch('scripts.run_nightly.scan_nse500') as scan, \
         patch('scripts.run_nightly.upload_db'):
        main(['--skip-kronos'])
    scan.assert_not_called()
