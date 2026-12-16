"""
Full-day MBO processing pipeline.

Loads MBO data for one day, runs OrderStateTracker + OrderBook,
computes 30 lifecycle features at 1s cadence during RTH.
Outputs parquet file.
"""

import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# Add nq_ts_rl_work to path for mbo_parser and book imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'nq_ts_rl_work'))

from src.features.mbo_parser import (
    parse_dbn_chunked, load_day, filter_rth, get_rth_bounds_ns,
    ACT_ADD, ACT_CANCEL, ACT_MODIFY, ACT_TRADE, ACT_FILL, ACT_RESET,
    SIDE_BID, SIDE_ASK, SIDE_NONE,
    EVENT_DTYPE, NS_PER_HOUR, NS_PER_MIN,
)
from src.features.book import OrderBook

from .order_state_tracker import OrderStateTracker
from .mbo_lifecycle_features import (
    compute_all_features, BookSnapshotBuffer, ALL_FEATURE_NAMES,
)

logger = logging.getLogger(__name__)


def load_day_chunked(date_str: str) -> Optional[np.ndarray]:
    """Load one day from monthly DBN using chunked parsing with date filter.

    Much faster than load_day() which loads the entire month into memory.
    """
    import databento as db

    ym = f"{date_str[:4]}-{date_str[4:6]}"
    monthly_path = Path(f'NQ_MBO_{ym}.dbn.zst')

    if not monthly_path.exists():
        logger.warning(f"No monthly file: {monthly_path}")
        return None

    logger.info(f"Loading {date_str} from {monthly_path.name} (chunked)...")

    dt_obj = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    day_start_ns = int(dt_obj.timestamp() * 1e9)
    day_end_ns = day_start_ns + 24 * NS_PER_HOUR

    store = db.DBNStore.from_file(monthly_path)
    PRICE_SCALE = 1_000_000_000

    all_chunks = []
    total = 0

    for chunk in store.to_ndarray(count=2_000_000):
        if 'ts_event' not in chunk.dtype.names:
            continue

        ts_raw = chunk['ts_event']
        if ts_raw.dtype.kind == 'M':
            ts_ns = ts_raw.astype('datetime64[ns]').astype(np.int64)
        else:
            ts_ns = ts_raw.astype(np.int64)

        mask = (ts_ns >= day_start_ns) & (ts_ns < day_end_ns)
        if mask.sum() == 0:
            if total > 0 and ts_ns.min() >= day_end_ns:
                break
            continue

        sub = chunk[mask]
        n = len(sub)
        events = np.zeros(n, dtype=EVENT_DTYPE)
        events['ts_event'] = ts_ns[mask]

        act_vals = sub['action']
        if act_vals.dtype.kind == 'S':
            events['action'][act_vals == b'T'] = ACT_TRADE
            events['action'][act_vals == b'A'] = ACT_ADD
            events['action'][act_vals == b'C'] = ACT_CANCEL
            events['action'][act_vals == b'M'] = ACT_MODIFY
            events['action'][act_vals == b'R'] = ACT_RESET
            events['action'][act_vals == b'F'] = ACT_FILL
        else:
            events['action'][act_vals == 84] = ACT_TRADE
            events['action'][act_vals == 65] = ACT_ADD
            events['action'][act_vals == 67] = ACT_CANCEL
            events['action'][act_vals == 77] = ACT_MODIFY
            events['action'][act_vals == 82] = ACT_RESET
            events['action'][act_vals == 70] = ACT_FILL

        side_vals = sub['side']
        if side_vals.dtype.kind == 'S':
            events['side'][side_vals == b'A'] = SIDE_ASK
            events['side'][side_vals == b'B'] = SIDE_BID
            events['side'][side_vals == b'N'] = SIDE_NONE
        else:
            events['side'][side_vals == 65] = SIDE_ASK
            events['side'][side_vals == 66] = SIDE_BID
            events['side'][side_vals == 78] = SIDE_NONE

        events['price'] = sub['price'].astype(np.float64) / PRICE_SCALE
        if 'size' in sub.dtype.names:
            events['size'] = sub['size'].astype(np.int32)
        if 'order_id' in sub.dtype.names:
            events['order_id'] = sub['order_id'].astype(np.uint64)
        if 'instrument_id' in sub.dtype.names:
            events['instrument_id'] = sub['instrument_id'].astype(np.uint32)

        is_trade = (events['action'] == ACT_TRADE) | (events['action'] == ACT_FILL)
        events['flags'][is_trade] = 1

        all_chunks.append(events)
        total += n

    if not all_chunks:
        return None

    result = np.concatenate(all_chunks)
    result.sort(order='ts_event')
    logger.info(f"  Loaded {len(result):,} events for {date_str}")
    return result


def process_single_day(
    date_str: str,
    output_dir: Path,
    events: Optional[np.ndarray] = None,
) -> Optional[pd.DataFrame]:
    """
    Process one day of MBO data and produce 30 features at 1s cadence.

    Args:
        date_str: YYYYMMDD format
        output_dir: Directory for output parquet files
        events: Pre-loaded events (optional, loads from disk if None)

    Returns:
        DataFrame with 30 features or None if no data
    """
    t0 = time.time()
    logger.info(f"Processing {date_str}...")

    # Load events if not provided
    if events is None:
        events = load_day_chunked(date_str)
        if events is None or len(events) == 0:
            logger.warning(f"No data for {date_str}")
            return None

    # Filter to front-month instrument
    from src.features.mbo_parser import get_instrument_id_for_contract
    front_inst = get_instrument_id_for_contract(events)
    if front_inst is not None:
        inst_mask = events['instrument_id'] == front_inst
        events = events[inst_mask]
        logger.info(f"  Filtered to instrument {front_inst}: {len(events):,} events")

    # Get RTH boundaries
    dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt.timestamp() * 1e9)
    rth_start_off, rth_end_off = get_rth_bounds_ns(date_str)
    rth_start_ns = midnight_ns + rth_start_off
    rth_end_ns = midnight_ns + rth_end_off

    # Initialize tracker, book, and snapshot buffer
    tracker = OrderStateTracker(completed_buffer_size=500_000)
    book = OrderBook(n_levels=5)
    book_snapshots = BookSnapshotBuffer(maxlen=100_000)

    # 1-second feature ticks during RTH (start 60s in for warmup)
    tick_interval_ns = int(1e9)
    warmup_ns = int(60e9)
    next_tick = rth_start_ns + warmup_ns
    snapshot_interval_ns = int(100e6)  # Record BBO snapshot every 100ms
    next_snapshot = rth_start_ns

    feature_rows = []
    n_events_processed = 0

    # Process ALL events (including pre-RTH) to build valid book state
    for i in range(len(events)):
        ts = int(events[i]['ts_event'])
        action = int(events[i]['action'])
        side = int(events[i]['side'])
        price = float(events[i]['price'])
        size = int(events[i]['size'])
        order_id = int(events[i]['order_id'])

        if price <= 0 or action == ACT_RESET:
            if action == ACT_RESET:
                book.reset()
            continue

        # Update book → get BBO
        bb, bbs, ba, bas = book.process_event(action, side, price, size, order_id)

        # Update tracker BBO
        if bb > 0 and ba > 0:
            tracker.update_bbo(bb, ba)

        # Process in tracker
        tracker.process_event(order_id, action, side, price, size, ts)
        n_events_processed += 1

        # Record BBO snapshots at 100ms intervals during RTH
        if ts >= rth_start_ns and ts >= next_snapshot and ts < rth_end_ns:
            if bb > 0 and ba > 0:
                # Sum of top-3 depth per side
                lob = book.get_lob_snapshot()
                bid_depth_3 = float(lob[:3, 1].sum())
                ask_depth_3 = float(lob[:3, 3].sum())
                book_snapshots.append(ts, bb, ba, bid_depth_3, ask_depth_3)
            next_snapshot += snapshot_interval_ns

        # Compute features at each 1s tick during RTH
        while ts >= next_tick and next_tick < rth_end_ns:
            features = compute_all_features(tracker, next_tick, book_snapshots)
            features['timestamp_ns'] = next_tick
            feature_rows.append(features)
            next_tick += tick_interval_ns

        # Progress logging
        if n_events_processed % 5_000_000 == 0:
            elapsed = time.time() - t0
            logger.info(f"  {n_events_processed:,} events, "
                        f"{len(feature_rows)} features, "
                        f"{elapsed:.1f}s elapsed")

    if not feature_rows:
        logger.warning(f"No feature rows for {date_str}")
        return None

    # Build DataFrame
    df = pd.DataFrame(feature_rows)

    # Ensure correct column order
    cols = ['timestamp_ns'] + ALL_FEATURE_NAMES
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0
    df = df[cols]

    # Cast features to float32
    for c in ALL_FEATURE_NAMES:
        df[c] = df[c].astype(np.float32)

    # Save as parquet
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"mbo_features_{date_str}.parquet"
    df.to_parquet(out_path, index=False)

    elapsed = time.time() - t0
    logger.info(
        f"  Done {date_str}: {len(df)} rows, {n_events_processed:,} events, "
        f"active={tracker.get_active_count()}, max_active={tracker.get_max_active()}, "
        f"{elapsed:.1f}s"
    )

    return df


def process_all_days(output_dir: str = 'output'):
    """Process all available days."""
    import glob

    # Find all processed days to get date list
    processed_dir = Path('nq_ts_rl_work/data/processed_v3')
    day_files = sorted(processed_dir.glob('*.npz'))

    dates = [f.stem for f in day_files]
    logger.info(f"Found {len(dates)} days to process")

    for date_str in dates:
        out_path = Path(output_dir) / f"mbo_features_{date_str}.parquet"
        if out_path.exists():
            logger.info(f"Skipping {date_str} (already exists)")
            continue

        try:
            process_single_day(date_str, output_dir)
        except Exception as e:
            logger.error(f"Failed {date_str}: {e}")
            import traceback
            traceback.print_exc()
            continue


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')

    if len(sys.argv) > 1:
        date_str = sys.argv[1]
        process_single_day(date_str, 'output')
    else:
        process_all_days()
