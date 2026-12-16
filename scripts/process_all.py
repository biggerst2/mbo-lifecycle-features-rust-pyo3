"""
Batch process all days — run as: python3 scripts/process_all.py

Processes each day through the full MBO feature pipeline.
Skips days that already have output parquet files.
Logs progress to stdout and output/processing_log.json.
"""

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
logger = logging.getLogger('batch')

from nq_mbo.process_day import process_single_day

OUTPUT_DIR = 'output'
PROCESSED_V3 = Path('nq_ts_rl_work/data/processed_v3')


def main():
    dates = sorted([f.stem for f in PROCESSED_V3.glob('*.npz')])
    logger.info(f"Found {len(dates)} days to process")

    results = {}
    log_path = Path(OUTPUT_DIR) / 'processing_log.json'

    # Load existing log
    if log_path.exists():
        with open(log_path) as f:
            results = json.load(f)

    for i, date_str in enumerate(dates):
        out_path = Path(OUTPUT_DIR) / f'mbo_features_{date_str}.parquet'

        if out_path.exists():
            logger.info(f"[{i+1}/{len(dates)}] Skipping {date_str} (exists)")
            continue

        logger.info(f"[{i+1}/{len(dates)}] Processing {date_str}...")
        t0 = time.time()

        try:
            df = process_single_day(date_str, OUTPUT_DIR)
            elapsed = time.time() - t0

            if df is not None:
                results[date_str] = {
                    'status': 'ok',
                    'n_rows': len(df),
                    'elapsed_s': round(elapsed, 1),
                }
                logger.info(f"  Done: {len(df)} rows in {elapsed:.1f}s")
            else:
                results[date_str] = {'status': 'no_data', 'elapsed_s': round(elapsed, 1)}

        except Exception as e:
            elapsed = time.time() - t0
            results[date_str] = {
                'status': 'error',
                'error': str(e),
                'elapsed_s': round(elapsed, 1),
            }
            logger.error(f"  Failed: {e}")
            import traceback
            traceback.print_exc()

        # Save log after each day
        with open(log_path, 'w') as f:
            json.dump(results, f, indent=2)

    # Summary
    n_ok = sum(1 for v in results.values() if v.get('status') == 'ok')
    n_err = sum(1 for v in results.values() if v.get('status') == 'error')
    total_time = sum(v.get('elapsed_s', 0) for v in results.values())
    logger.info(f"\nBatch complete: {n_ok} ok, {n_err} errors, {total_time/3600:.1f}h total")


if __name__ == '__main__':
    main()
