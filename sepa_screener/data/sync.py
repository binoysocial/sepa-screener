"""Sync sepa.db with a Hugging Face Dataset repo.

Nightly GitHub Actions job calls upload_db(); the Streamlit Space calls
download_latest_db() on startup / refresh. Both are no-ops-with-log when
SEPA_DATASET_REPO is unset so local development keeps working offline.
"""
import os
import shutil
import logging

from huggingface_hub import hf_hub_download, HfApi

logger = logging.getLogger(__name__)

DB_FILENAME = 'sepa.db'


def _repo_id() -> str:
    return os.environ.get('SEPA_DATASET_REPO', '')


def download_latest_db(dest_path: str) -> bool:
    """Download newest sepa.db from the HF Dataset into dest_path.

    Returns True when dest_path now holds the latest version, False on any
    failure (unset env, network error, file lock). Never raises.
    """
    repo_id = _repo_id()
    if not repo_id:
        logger.info('SEPA_DATASET_REPO unset — skipping DB download')
        return False
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename=DB_FILENAME,
            repo_type='dataset',
            token=os.environ.get('HF_TOKEN') or None,
        )
        shutil.copyfile(cached, dest_path)
        logger.info('Downloaded latest %s from %s', DB_FILENAME, repo_id)
        return True
    except Exception as exc:
        logger.warning('DB download failed: %s', exc)
        return False


def upload_db(src_path: str) -> None:
    """Upload sepa.db to the HF Dataset. Raises on failure — the nightly
    job must fail loudly rather than silently serve stale data."""
    repo_id = _repo_id()
    if not repo_id:
        raise RuntimeError('SEPA_DATASET_REPO env var is required for upload')
    api = HfApi(token=os.environ.get('HF_TOKEN') or None)
    api.upload_file(
        path_or_fileobj=src_path,
        path_in_repo=DB_FILENAME,
        repo_id=repo_id,
        repo_type='dataset',
    )
