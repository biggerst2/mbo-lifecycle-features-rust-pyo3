"""
Verification script for OrderStateTracker — run on 1 day of MBO data.
"""

import logging
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
NQ_TS_RL = PROJECT_ROOT.parent / 'nq_ts_rl_work'

# Add both to path: nq_ts_rl_work for src.features.*, nq_mbo_features for nq_mbo.*
sys.path.insert(0, str(NQ_TS_RL))
sys.path.insert(0, str(PROJECT_ROOT))

from src.features.mbo_parser import (
    load_day, filter_rth, get_rth_bounds_ns, get_instrument_id_for_contract,
    ACT_ADD, ACT_CANCEL, ACT_MODIFY, ACT_TRADE, ACT_FILL, ACT_RESET,
    SIDE_BID, SIDE_ASK,
)
from src.features.book import OrderBook
from nq_mbo.order_state_tracker import OrderStateTracker
from nq_mbo.mbo_lifecycle_features import (
    compute_all_features, BookSnapshotBuffer, ALL_FEATURE_NAMES,
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(name)s %(message)s')
logger = logging.getLogger('verify')


def get_data_dirs():
    base = Path('.')
    raw = base / 'nq_ts_rl_work' / 'data' / 'raw'
    return {
        'monthly': base,
        'raw_sep': raw / 'NQ_MBO_sep2025',
        'raw_oct': raw / 'NQ_MBO_oct2025',
        'raw_nov': raw / 'NQ_MBO_nov2025',
        'raw_dec': raw / 'NQ_MBO_dec2025',
        'raw_jan': raw / 'NQ_MBO_jan2026',
        'raw_feb': raw / 'NQ_MBO_feb2026',
    }


def verify_tracker(date_str: str):
    """Run all verification checks on one day."""
    print(f"\n{'='*60}")
    print(f"  VERIFICATION: OrderStateTracker on {date_str}")
    print(f"{'='*60}\n")

    t0 = time.time()
    data_dirs = get_data_dirs()
    events = load_day(date_str, data_dirs)
    if events is None:
        print("ERROR: No data found")
        return

    front_inst = get_instrument_id_for_contract(events)
    if front_inst is not None:
        events = events[events['instrument_id'] == front_inst]

    rth_events = filter_rth(events, date_str)
    print(f"Loaded {len(rth_events):,} RTH events in {time.time()-t0:.1f}s\n")

    tracker = OrderStateTracker(completed_buffer_size=1_000_000)
    book = OrderBook(n_levels=5)

    total_adds = 0
    total_cancels = 0
    total_fills = 0

    for i in range(len(rth_events)):
        action = int(rth_events[i]['action'])
        side = int(rth_events[i]['side'])
        price = float(rth_events[i]['price'])
        size = int(rth_events[i]['size'])
        order_id = int(rth_events[i]['order_id'])
        ts = int(rth_events[i]['ts_event'])

        if price <= 0 or action == ACT_RESET:
            if action == ACT_RESET:
                book.reset()
            continue

        bb, bbs, ba, bas = book.process_event(action, side, price, size, order_id)
        if bb > 0 and ba > 0:
            tracker.update_bbo(bb, ba)

        tracker.process_event(order_id, action, side, price, size, ts)

        if action == ACT_ADD:
            total_adds += 1
        elif action == ACT_CANCEL:
            total_cancels += 1
        elif action in (ACT_TRADE, ACT_FILL):
            total_fills += 1

    max_active = tracker.get_max_active()
    cancel_rate = total_cancels / max(total_cancels + total_fills, 1)

    cancelled_lifetimes = []
    fleeting_count = 0
    FLEETING_NS = 100_000_000

    for c in tracker.completed:
        if c.end_reason == 'cancelled':
            cancelled_lifetimes.append(c.lifetime_ns)
            if c.lifetime_ns < FLEETING_NS:
                fleeting_count += 1

    if cancelled_lifetimes:
        median_lifetime_s = np.median(cancelled_lifetimes) / 1e9
        fleeting_ratio = fleeting_count / len(cancelled_lifetimes)
    else:
        median_lifetime_s = 0
        fleeting_ratio = 0

    events_without_add = tracker.stats['events_without_add']
    total_non_add = total_cancels + total_fills + tracker.stats['modifies_bid'] + tracker.stats['modifies_ask']

    checks = [
        ("Max active orders", max_active, 500, 10_000,
         "If >50K: cancels not processed. If <50: filter problem."),
        ("Total adds (RTH)", total_adds, 500_000, 5_000_000,
         "Depends on day volatility."),
        ("Cancel rate", cancel_rate, 0.60, 0.95,
         "NQ has high cancel rate."),
        ("Median lifetime (cancelled, seconds)", median_lifetime_s, 0.05, 5.0,
         "Mix of HFT (<100ms) and slower."),
        ("Fleeting ratio (<100ms / cancels)", fleeting_ratio, 0.10, 0.60,
         "HFT fraction."),
    ]

    all_pass = True
    for name, value, low, high, note in checks:
        if isinstance(value, float):
            in_range = low <= value <= high
            val_str = f"{value:,.4f}"
        else:
            in_range = low <= value <= high
            val_str = f"{value:,}"
        status = "OK" if in_range else "WARNING"
        if not in_range:
            all_pass = False
        print(f"  [{status:^7}] {name}: {val_str}")
        print(f"           Expected: [{low:,} - {high:,}]")
        if not in_range:
            print(f"           NOTE: {note}")
        print()

    pct_without_add = events_without_add / max(total_non_add, 1) * 100
    status = "OK" if pct_without_add < 1.0 else "WARNING"
    if pct_without_add >= 1.0:
        all_pass = False
    print(f"  [{status:^7}] Events without matching Add: {events_without_add:,} ({pct_without_add:.2f}%)")
    print(f"           Expected: <1%\n")

    print(f"--- Summary ---")
    print(f"  Total events: {len(rth_events):,}")
    print(f"  Adds: {total_adds:,}  Cancels: {total_cancels:,}  Fills: {total_fills:,}")
    print(f"  Completed: {len(tracker.completed):,}  Active at end: {tracker.get_active_count():,}")
    print(f"  Icebergs: {len(tracker.iceberg_events):,}  Trades: {len(tracker.trade_events):,}")
    print(f"  Time: {time.time()-t0:.1f}s\n")

    if all_pass:
        print("  *** ALL CHECKS PASSED ***")
    else:
        print("  *** SOME CHECKS OUTSIDE EXPECTED RANGE ***")

    # Feature computation test
    print(f"\n--- Feature Test ---")
    book_snaps = BookSnapshotBuffer()
    T_ns = int(rth_events[-1]['ts_event'])
    features = compute_all_features(tracker, T_ns, book_snaps)
    for name in ALL_FEATURE_NAMES:
        v = features[name]
        ok = "OK" if np.isfinite(v) else "ERR"
        print(f"    [{ok}] {name}: {v:.6f}")


if __name__ == '__main__':
    date_str = sys.argv[1] if len(sys.argv) > 1 else '20250901'
    verify_tracker(date_str)
