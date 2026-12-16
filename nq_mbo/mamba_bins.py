"""
Mamba 100ms Bin Pipeline — Step 5 of Vecka 1-3 spec.

Aggregates MBO events into 100ms bins with 20 features per bin.
Output: numpy files per day + metadata JSON.

Features per bin:
 [0]  ofi_level1: bid_vol_added - ask_vol_added (level 1 proxy)
 [1]  ofi_level2: placeholder (requires multi-level tracking)
 [2]  ofi_level3: placeholder
 [3]  queue_imbalance: (bid_vol - ask_vol) / (bid_vol + ask_vol + 1)
 [4]  microprice: relative to mid, in ticks
 [5]  spread_ticks: (best_ask - best_bid) / tick_size
 [6]  cancel_to_trade_ratio: (cancels) / max(trades, 1)
 [7]  log_volume: log1p(total_trade_vol)
 [8]  trade_flow_imbalance: (buy - sell) / max(total, 1)
 [9]  log_n_events: log1p(n_events)
 [10] bid_depth_level1
 [11] bid_depth_level2
 [12] bid_depth_level3
 [13] ask_depth_level1
 [14] ask_depth_level2
 [15] ask_depth_level3
 [16] add_cancel_ratio_bid: bid_adds / max(bid_cancels, 1)
 [17] add_cancel_ratio_ask: ask_adds / max(ask_cancels, 1)
 [18] log_time_since_last_trade: log1p(ns since last trade)
 [19] vpin_estimate: abs(buy - sell) / max(total, 1)
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))

from src.features.mbo_parser import (
    load_day, filter_rth, get_rth_bounds_ns, get_instrument_id_for_contract,
    ACT_ADD, ACT_CANCEL, ACT_MODIFY, ACT_TRADE, ACT_FILL, ACT_RESET,
    SIDE_BID, SIDE_ASK,
    NS_PER_HOUR, NS_PER_MIN, EVENT_DTYPE,
)
from src.features.book import OrderBook
from .process_day import load_day_chunked

logger = logging.getLogger(__name__)

TICK_SIZE = 0.25
BIN_WIDTH_NS = 100_000_000  # 100ms
N_FEATURES = 20

FEATURE_NAMES = [
    'ofi_level1', 'ofi_level2', 'ofi_level3',
    'queue_imbalance', 'microprice', 'spread_ticks',
    'cancel_to_trade_ratio', 'log_volume', 'trade_flow_imbalance',
    'log_n_events',
    'bid_depth_level1', 'bid_depth_level2', 'bid_depth_level3',
    'ask_depth_level1', 'ask_depth_level2', 'ask_depth_level3',
    'add_cancel_ratio_bid', 'add_cancel_ratio_ask',
    'log_time_since_last_trade', 'vpin_estimate',
]

assert len(FEATURE_NAMES) == N_FEATURES


def compute_100ms_bins(events: np.ndarray, rth_start_ns: int, rth_end_ns: int) -> np.ndarray:
    """
    Aggregate MBO events into 100ms bins with 20 features per bin.

    Args:
        events: Structured array with EVENT_DTYPE, sorted by ts_event
        rth_start_ns: RTH start in nanoseconds
        rth_end_ns: RTH end in nanoseconds

    Returns:
        np.ndarray shape (n_bins, 20), dtype float32
    """
    n_bins = int((rth_end_ns - rth_start_ns) / BIN_WIDTH_NS)
    features = np.zeros((n_bins, N_FEATURES), dtype=np.float32)

    # Book for BBO/depth tracking
    book = OrderBook(n_levels=3)

    # Per-bin accumulators
    bid_vol_add = 0
    ask_vol_add = 0
    bid_adds = 0
    ask_adds = 0
    bid_cancels = 0
    ask_cancels = 0
    trade_buy_vol = 0
    trade_sell_vol = 0
    n_events = 0
    last_trade_ts = rth_start_ns

    current_bin = 0
    bin_start = rth_start_ns
    bin_end = bin_start + BIN_WIDTH_NS

    # Process ALL events (including pre-RTH for book warmup)
    for i in range(len(events)):
        ts = int(events[i]['ts_event'])
        action = int(events[i]['action'])
        side = int(events[i]['side'])
        price = float(events[i]['price'])
        size = int(events[i]['size'])
        order_id = int(events[i]['order_id'])

        if price <= 0:
            if action == ACT_RESET:
                book.reset()
            continue

        # Update book
        book.process_event(action, side, price, size, order_id)

        # Skip pre-RTH events for binning
        if ts < rth_start_ns:
            continue

        # Finalize bins up to current timestamp
        while ts >= bin_end and current_bin < n_bins:
            # Get book state
            bb = book.best_bid
            ba = book.best_ask
            bbs = book.best_bid_sz
            bas = book.best_ask_sz
            lob = book.get_lob_snapshot()

            total_trade = trade_buy_vol + trade_sell_vol
            total_cancel = bid_cancels + ask_cancels

            # Finalize feature vector
            mid = (bb + ba) / 2.0 if bb > 0 and ba > 0 else 0.0

            features[current_bin, 0] = bid_vol_add - ask_vol_add  # ofi_level1
            features[current_bin, 1] = 0.0  # ofi_level2 (placeholder)
            features[current_bin, 2] = 0.0  # ofi_level3 (placeholder)
            features[current_bin, 3] = (bid_vol_add - ask_vol_add) / max(bid_vol_add + ask_vol_add, 1)
            if mid > 0 and bbs + bas > 0:
                microprice = (ba * bbs + bb * bas) / (bbs + bas)
                features[current_bin, 4] = (microprice - mid) / TICK_SIZE
            features[current_bin, 5] = (ba - bb) / TICK_SIZE if bb > 0 and ba > 0 else 0.0
            features[current_bin, 6] = total_cancel / max(total_trade, 1)
            features[current_bin, 7] = np.log1p(total_trade)
            features[current_bin, 8] = (trade_buy_vol - trade_sell_vol) / max(total_trade, 1)
            features[current_bin, 9] = np.log1p(n_events)
            features[current_bin, 10] = lob[0, 1]  # bid depth L1
            features[current_bin, 11] = lob[1, 1]  # bid depth L2
            features[current_bin, 12] = lob[2, 1]  # bid depth L3
            features[current_bin, 13] = lob[0, 3]  # ask depth L1
            features[current_bin, 14] = lob[1, 3]  # ask depth L2
            features[current_bin, 15] = lob[2, 3]  # ask depth L3
            features[current_bin, 16] = bid_adds / max(bid_cancels, 1)
            features[current_bin, 17] = ask_adds / max(ask_cancels, 1)
            features[current_bin, 18] = np.log1p(bin_start - last_trade_ts) if last_trade_ts < bin_start else 0.0
            features[current_bin, 19] = abs(trade_buy_vol - trade_sell_vol) / max(total_trade, 1)

            # Reset accumulators
            bid_vol_add = ask_vol_add = 0
            bid_adds = ask_adds = 0
            bid_cancels = ask_cancels = 0
            trade_buy_vol = trade_sell_vol = 0
            n_events = 0

            current_bin += 1
            bin_start = bin_end
            bin_end = bin_start + BIN_WIDTH_NS

        if current_bin >= n_bins:
            break

        # Accumulate into current bin
        n_events += 1

        if action == ACT_ADD:
            if side == SIDE_BID:
                bid_adds += 1
                bid_vol_add += size
            elif side == SIDE_ASK:
                ask_adds += 1
                ask_vol_add += size
        elif action == ACT_CANCEL:
            if side == SIDE_BID:
                bid_cancels += 1
            elif side == SIDE_ASK:
                ask_cancels += 1
        elif action in (ACT_TRADE, ACT_FILL):
            if side == SIDE_BID:
                trade_buy_vol += size
            elif side == SIDE_ASK:
                trade_sell_vol += size
            last_trade_ts = ts

    return features[:current_bin]


def process_day_bins(date_str: str, output_dir: str,
                     events: np.ndarray = None) -> bool:
    """Process one day and save 100ms bins as numpy."""
    t0 = time.time()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    out_npy = output_dir / f'mamba_bins_{date_str}.npy'
    out_json = output_dir / f'mamba_bins_{date_str}.json'

    if out_npy.exists():
        logger.info(f"Skipping {date_str} (exists)")
        return True

    # Load events
    if events is None:
        events = load_day_chunked(date_str)
        if events is None:
            logger.warning(f"No data for {date_str}")
            return False
    front_inst = get_instrument_id_for_contract(events)
    if front_inst is not None:
        events = events[events['instrument_id'] == front_inst]

    # Get RTH bounds
    dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt.timestamp() * 1e9)
    rth_start_off, rth_end_off = get_rth_bounds_ns(date_str)
    rth_start_ns = midnight_ns + rth_start_off
    rth_end_ns = midnight_ns + rth_end_off

    # Compute bins
    bins = compute_100ms_bins(events, rth_start_ns, rth_end_ns)

    # Save
    np.save(out_npy, bins)

    metadata = {
        'date': date_str,
        'n_bins': int(bins.shape[0]),
        'bin_width_ms': 100,
        'rth_start_ns': int(rth_start_ns),
        'rth_end_ns': int(rth_end_ns),
        'feature_names': FEATURE_NAMES,
        'n_events': int(len(events)),
    }
    with open(out_json, 'w') as f:
        json.dump(metadata, f, indent=2)

    elapsed = time.time() - t0
    logger.info(f"  {date_str}: {bins.shape[0]} bins, {elapsed:.1f}s")

    # Verify no NaN
    n_nan = np.isnan(bins).sum()
    if n_nan > 0:
        logger.warning(f"  {date_str}: {n_nan} NaN values in bins!")

    return True


def process_all_days(output_dir: str = 'output/mamba_bins'):
    """Process all available days."""
    processed_dir = Path('nq_ts_rl_work/data/processed_v3')
    dates = sorted([f.stem for f in processed_dir.glob('*.npz')])

    logger.info(f"Processing {len(dates)} days for Mamba bins")
    for date_str in dates:
        try:
            process_day_bins(date_str, output_dir)
        except Exception as e:
            logger.error(f"Failed {date_str}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')

    if len(sys.argv) > 1:
        process_day_bins(sys.argv[1], 'output/mamba_bins')
    else:
        process_all_days()
