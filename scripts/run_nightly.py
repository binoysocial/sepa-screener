"""Nightly job: SEPA pipeline -> Kronos NSE500 scan -> upload DB to HF Dataset.

Run by GitHub Actions (see .github/workflows/nightly.yml). Exits nonzero on
fatal errors so the workflow run shows red.
"""
import sys
import argparse
import logging
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sepa_screener.scheduler import run_pipeline, DB_PATH
from sepa_screener.data.db import init_db
from sepa_screener.engine.kronos_scan import scan_nse500
from sepa_screener.data.sync import upload_db

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s %(levelname)s %(message)s')
logger = logging.getLogger('nightly')


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-kronos', action='store_true',
                        help='run SEPA pipeline + upload only')
    args = parser.parse_args(argv)

    logger.info('=== SEPA pipeline ===')
    run_pipeline()

    if not args.skip_kronos:
        logger.info('=== Kronos NSE500 scan ===')
        conn = init_db(str(DB_PATH))
        for done, total, sym in scan_nse500(conn, force=True):
            if done % 25 == 0 or done == total:
                logger.info('Kronos scan progress: %d/%d (%s)', done, total, sym)

    logger.info('=== Upload DB ===')
    upload_db(str(DB_PATH))
    logger.info('Nightly run complete')


if __name__ == '__main__':
    main(sys.argv[1:])
