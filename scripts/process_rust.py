"""
Fast batch processor using Rust engine.
Replaces the Python event loop with compiled Rust for ~50-100x speedup.
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
logger = logging.getLogger('rust_batch')

import rust_engine
from src.features.mbo_parser import (
    get_rth_bounds_ns, get_instrument_id_for_contract,
    NS_PER_HOUR,
)
from nq_mbo.process_day import load_day_chunked
from nq_mbo.mbo_lifecycle_features import ALL_FEATURE_NAMES

MBO_OUTPUT = Path('output')
BINS_OUTPUT = Path('output/mamba_bins')
PROCESSED_V3 = Path('nq_ts_rl_work/data/processed_v3')


def process_day_rust(date_str: str) -> dict:
    """Load data, run Rust engine for both MBO features and Mamba bins."""
    t0 = time.time()

    mbo_path = MBO_OUTPUT / f'mbo_features_{date_str}.parquet'
    bin_path = BINS_OUTPUT / f'mamba_bins_{date_str}.npy'

    mbo_done = mbo_path.exists()
    bin_done = bin_path.exists()

    if mbo_done and bin_done:
        return {'status': 'skipped', 'elapsed_s': 0}

    # Load events
    events = load_day_chunked(date_str)
    if events is None or len(events) == 0:
        return {'status': 'no_data', 'elapsed_s': round(time.time() - t0, 1)}

    # Get front-month instrument
    front_inst = get_instrument_id_for_contract(events)
    target_inst = int(front_inst) if front_inst is not None else 0

    # RTH bounds
    dt_obj = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt_obj.timestamp() * 1e9)
    rth_start_off, rth_end_off = get_rth_bounds_ns(date_str)
    rth_start = midnight_ns + rth_start_off
    rth_end = midnight_ns + rth_end_off

    t_load = time.time() - t0
    result = {'n_events': len(events), 'load_s': round(t_load, 1)}

    # Extract numpy arrays from structured array
    ts = events['ts_event'].copy()
    act = events['action'].copy()
    sid = events['side'].copy()
    px = events['price'].copy()
    sz = events['size'].copy()
    oid = events['order_id'].copy()
    iid = events['instrument_id'].copy()

    # MBO features via Rust
    if not mbo_done:
        t1 = time.time()
        features, timestamps = rust_engine.process_day(
            ts, act, sid, px, sz, oid, iid,
            rth_start, rth_end, target_inst
        )
        t_feat = time.time() - t1

        # Save as parquet
        df = pd.DataFrame(features, columns=ALL_FEATURE_NAMES)
        df.insert(0, 'timestamp_ns', timestamps)
        df.to_parquet(mbo_path, index=False)

        result['mbo_rows'] = len(df)
        result['mbo_s'] = round(t_feat, 1)
        logger.info(f"  MBO: {len(df)} rows in {t_feat:.1f}s")

    # Mamba bins via Rust
    if not bin_done:
        BINS_OUTPUT.mkdir(parents=True, exist_ok=True)
        t2 = time.time()
        bins = rust_engine.compute_mamba_bins(
            ts, act, sid, px, sz, oid, iid,
            rth_start, rth_end, target_inst
        )
        t_bins = time.time() - t2

        np.save(bin_path, bins)

        # Save metadata
        meta = {
            'date': date_str, 'n_bins': int(bins.shape[0]),
            'bin_width_ms': 100,
            'rth_start_ns': int(rth_start), 'rth_end_ns': int(rth_end),
            'feature_names': [
                'ofi_level1','ofi_level2','ofi_level3','queue_imbalance',
                'microprice','spread_ticks','cancel_to_trade_ratio','log_volume',
                'trade_flow_imbalance','log_n_events',
                'bid_depth_level1','bid_depth_level2','bid_depth_level3',
                'ask_depth_level1','ask_depth_level2','ask_depth_level3',
                'add_cancel_ratio_bid','add_cancel_ratio_ask',
                'log_time_since_last_trade','vpin_estimate',
            ],
        }
        json_path = BINS_OUTPUT / f'mamba_bins_{date_str}.json'
        with open(json_path, 'w') as f:
            json.dump(meta, f, indent=2)

        result['bins'] = int(bins.shape[0])
        result['bins_s'] = round(t_bins, 1)
        logger.info(f"  Bins: {bins.shape[0]} in {t_bins:.1f}s")

    result['elapsed_s'] = round(time.time() - t0, 1)
    result['status'] = 'ok'
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', default=None)
    parser.add_argument('--end', default=None)
    parser.add_argument('--day', default=None, help='Single day to process')
    args = parser.parse_args()

    if args.day:
        dates = [args.day]
    else:
        dates = sorted([f.stem for f in PROCESSED_V3.glob('*.npz')])
        if args.start: dates = [d for d in dates if d >= args.start]
        if args.end: dates = [d for d in dates if d <= args.end]

    logger.info(f"Processing {len(dates)} days with Rust engine")

    log_path = MBO_OUTPUT / 'rust_batch_log.json'
    results = {}
    if log_path.exists():
        with open(log_path) as f:
            results = json.load(f)

    for i, date_str in enumerate(dates):
        logger.info(f"[{i+1}/{len(dates)}] {date_str}")
        try:
            r = process_day_rust(date_str)
            results[date_str] = r
            if r['status'] == 'skipped':
                logger.info(f"  skipped")
            else:
                logger.info(f"  {r['status']} in {r['elapsed_s']:.0f}s total")
        except Exception as e:
            results[date_str] = {'status': f'error: {e}', 'elapsed_s': 0}
            logger.error(f"  Error: {e}")
            import traceback; traceback.print_exc()

        with open(log_path, 'w') as f:
            json.dump(results, f, indent=2)

    n_ok = sum(1 for v in results.values() if v.get('status') == 'ok')
    total_h = sum(v.get('elapsed_s', 0) for v in results.values()) / 3600
    logger.info(f"Done: {n_ok}/{len(dates)} ok, {total_h:.1f}h total")


if __name__ == '__main__':
    main()
