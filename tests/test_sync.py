from unittest.mock import patch, MagicMock


def test_download_returns_false_without_repo_env(monkeypatch, tmp_path):
    monkeypatch.delenv('SEPA_DATASET_REPO', raising=False)
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)
    assert sync.download_latest_db(str(tmp_path / 'sepa.db')) is False


def test_download_copies_cached_file(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)

    src = tmp_path / 'cached.db'
    src.write_bytes(b'dbdata')
    dest = tmp_path / 'sepa.db'
    with patch.object(sync, 'hf_hub_download', return_value=str(src)) as dl:
        assert sync.download_latest_db(str(dest)) is True
    assert dest.read_bytes() == b'dbdata'
    dl.assert_called_once()


def test_download_swallows_network_errors(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)
    with patch.object(sync, 'hf_hub_download', side_effect=OSError('offline')):
        assert sync.download_latest_db(str(tmp_path / 'sepa.db')) is False


def test_upload_calls_hf_api(monkeypatch, tmp_path):
    monkeypatch.setenv('SEPA_DATASET_REPO', 'user/sepa-data')
    monkeypatch.setenv('HF_TOKEN', 'hf_dummy')
    import importlib
    import sepa_screener.data.sync as sync
    importlib.reload(sync)

    src = tmp_path / 'sepa.db'
    src.write_bytes(b'x')
    api = MagicMock()
    with patch.object(sync, 'HfApi', return_value=api):
        sync.upload_db(str(src))
    api.upload_file.assert_called_once_with(
        path_or_fileobj=str(src),
        path_in_repo='sepa.db',
        repo_id='user/sepa-data',
        repo_type='dataset',
    )
