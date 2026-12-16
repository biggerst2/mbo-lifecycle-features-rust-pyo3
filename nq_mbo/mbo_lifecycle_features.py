"""
30 MBO Lifecycle Features — computed from OrderStateTracker at 1s cadence.

Groups:
  A: Lifecycle (11 features)
  B: Iceberg Detection (5 features)
  C: Spoofing Signatures (4 features)
  D: Flow & Aggression (5 features)
  E: Market Maker Activity (5 features)

ALL features are backward-looking only (no future data).

Performance: features share a single fetch of the widest needed window
(60s completed, 5m trades) and derive narrower windows via filtering,
eliminating redundant deque scans.
"""

import numpy as np
from collections import deque
from typing import Dict, List, Optional, Tuple

from .order_state_tracker import (
    OrderStateTracker, CompletedOrder, SIDE_BID, SIDE_ASK, TICK_SIZE,
)

# Feature names in canonical order
LIFECYCLE_FEATURES = [
    'cancel_rate_10s', 'cancel_rate_60s',
    'fleeting_ratio_10s', 'fleeting_ratio_60s',
    'median_lifetime_bid', 'median_lifetime_ask',
    'lifetime_asymmetry',
    'order_to_trade_ratio',
    'modification_rate', 'fill_rate',
    'mean_modifications_per_order',
]

ICEBERG_FEATURES = [
    'iceberg_refill_count_bid', 'iceberg_refill_count_ask',
    'iceberg_asymmetry',
    'iceberg_volume_fraction', 'absorption_ratio',
]

SPOOFING_FEATURES = [
    'large_cancel_ratio', 'deep_cancel_ratio',
    'cancel_cluster_score', 'depth_flash_count',
]

FLOW_FEATURES = [
    'vpin_mbo', 'aggressive_buy_ratio', 'aggressive_sell_ratio',
    'aggression_persistence', 'large_trade_fraction',
]

MM_FEATURES = [
    'quote_refresh_rate', 'quote_refresh_rate_change',
    'spread_widening_velocity', 'depth_depletion_rate',
    'bbo_presence_ratio',
]

ALL_FEATURE_NAMES = (
    LIFECYCLE_FEATURES + ICEBERG_FEATURES + SPOOFING_FEATURES
    + FLOW_FEATURES + MM_FEATURES
)

assert len(ALL_FEATURE_NAMES) == 30


def compute_lifecycle_features(tracker: OrderStateTracker, T_ns: int) -> Dict[str, float]:
    """Compute 11 lifecycle features at time T_ns.

    Optimized: single fetch of 60s window, derive 30s and 10s via filtering.
    """

    since_10s = T_ns - int(10e9)
    since_30s = T_ns - int(30e9)
    since_60s = T_ns - int(60e9)

    FLEETING_NS = 100_000_000  # 100ms

    # Single fetch of widest window (60s), then filter for narrower windows
    c60 = tracker.get_recent_completed(since_60s)

    # Partition into time windows (orders are not necessarily sorted, so filter)
    c30 = [o for o in c60 if o.end_time >= since_30s]
    c10 = [o for o in c60 if o.end_time >= since_10s]

    # --- 10s window ---
    n_cancelled_10 = sum(1 for o in c10 if o.end_reason == 'cancelled')
    n_total_10 = len(c10)
    cancel_rate_10s = n_cancelled_10 / max(n_total_10, 1)

    n_fleeting_10 = sum(1 for o in c10
                        if o.end_reason == 'cancelled' and o.lifetime_ns < FLEETING_NS)
    fleeting_ratio_10s = n_fleeting_10 / max(n_cancelled_10, 1)

    # --- 60s window ---
    n_cancelled_60 = sum(1 for o in c60 if o.end_reason == 'cancelled')
    n_total_60 = len(c60)
    cancel_rate_60s = n_cancelled_60 / max(n_total_60, 1)

    n_fleeting_60 = sum(1 for o in c60
                        if o.end_reason == 'cancelled' and o.lifetime_ns < FLEETING_NS)
    fleeting_ratio_60s = n_fleeting_60 / max(n_cancelled_60, 1)

    # --- 30s window: median lifetimes per side ---
    lifetimes_bid = []
    lifetimes_ask = []
    for o in c30:
        if o.side == SIDE_BID:
            lifetimes_bid.append(o.lifetime_ns / 1e9)
        elif o.side == SIDE_ASK:
            lifetimes_ask.append(o.lifetime_ns / 1e9)

    if not lifetimes_bid:
        lifetimes_bid = [0.0]
    if not lifetimes_ask:
        lifetimes_ask = [0.0]

    median_lifetime_bid = float(np.median(lifetimes_bid))
    median_lifetime_ask = float(np.median(lifetimes_ask))

    # Lifetime asymmetry: positive = bid lives longer = ask more aggressive
    eps = 1e-6
    lifetime_asymmetry = (median_lifetime_bid - median_lifetime_ask) / \
                         (median_lifetime_bid + median_lifetime_ask + eps)

    # --- 30s window: order-to-trade ratio ---
    n_trades_30 = sum(1 for o in c30 if o.end_reason == 'filled')
    order_to_trade_ratio = len(c30) / max(n_trades_30, 1)

    # --- Active orders: modification rate ---
    active_mods = [o.n_modifications for o in tracker.active.values()]
    modification_rate = float(np.mean(active_mods)) if active_mods else 0.0

    # --- 30s: fill rate ---
    fill_rate = n_trades_30 / max(len(c30), 1)

    # --- 30s: mean modifications per completed order ---
    mods_30 = [o.n_modifications for o in c30]
    mean_modifications_per_order = float(np.mean(mods_30)) if mods_30 else 0.0

    return {
        'cancel_rate_10s': cancel_rate_10s,
        'cancel_rate_60s': cancel_rate_60s,
        'fleeting_ratio_10s': fleeting_ratio_10s,
        'fleeting_ratio_60s': fleeting_ratio_60s,
        'median_lifetime_bid': median_lifetime_bid,
        'median_lifetime_ask': median_lifetime_ask,
        'lifetime_asymmetry': lifetime_asymmetry,
        'order_to_trade_ratio': order_to_trade_ratio,
        'modification_rate': modification_rate,
        'fill_rate': fill_rate,
        'mean_modifications_per_order': mean_modifications_per_order,
    }


def compute_iceberg_features(tracker: OrderStateTracker, T_ns: int) -> Dict[str, float]:
    """Compute 5 iceberg detection features at time T_ns."""

    since_60s = T_ns - int(60e9)

    ice_bid = tracker.get_recent_icebergs(since_60s, side=SIDE_BID)
    ice_ask = tracker.get_recent_icebergs(since_60s, side=SIDE_ASK)

    iceberg_refill_count_bid = float(len(ice_bid))
    iceberg_refill_count_ask = float(len(ice_ask))

    total_icebergs = iceberg_refill_count_bid + iceberg_refill_count_ask
    iceberg_asymmetry = (iceberg_refill_count_bid - iceberg_refill_count_ask) / \
                        (total_icebergs + 1.0)

    # Iceberg volume fraction: estimated iceberg volume / total fill volume in 60s
    ice_volume = sum(e.size for e in ice_bid) + sum(e.size for e in ice_ask)

    completed_60 = tracker.get_recent_completed(since_60s)
    total_fill_volume = sum(
        o.original_size * o.filled_fraction
        for o in completed_60 if o.end_reason == 'filled'
    )
    iceberg_volume_fraction = ice_volume / max(total_fill_volume, 1.0)

    # Absorption ratio: volume executed at a price level without price movement
    # Approximation: filled volume at BBO / total filled volume
    mid = tracker._mid_price()
    if mid > 0:
        bbo_fills = sum(
            o.original_size * o.filled_fraction
            for o in completed_60
            if o.end_reason == 'filled' and o.distance_from_mid <= 1.0
        )
        absorption_ratio = bbo_fills / max(total_fill_volume, 1.0)
    else:
        absorption_ratio = 0.0

    return {
        'iceberg_refill_count_bid': iceberg_refill_count_bid,
        'iceberg_refill_count_ask': iceberg_refill_count_ask,
        'iceberg_asymmetry': iceberg_asymmetry,
        'iceberg_volume_fraction': iceberg_volume_fraction,
        'absorption_ratio': absorption_ratio,
    }


def compute_spoofing_features(tracker: OrderStateTracker, T_ns: int) -> Dict[str, float]:
    """Compute 4 spoofing signature features at time T_ns."""

    c30 = tracker.get_recent_completed(T_ns - int(30e9))
    cancelled = [o for o in c30 if o.end_reason == 'cancelled']

    if not cancelled:
        return {
            'large_cancel_ratio': 0.0,
            'deep_cancel_ratio': 0.0,
            'cancel_cluster_score': 0.0,
            'depth_flash_count': 0.0,
        }

    # Median size of all completed orders
    all_sizes = [o.original_size for o in c30]
    median_size = float(np.median(all_sizes)) if all_sizes else 1.0

    # Large cancel ratio: cancelled orders with size > 2x median
    n_large_cancel = sum(1 for o in cancelled if o.original_size > 2 * median_size)
    large_cancel_ratio = n_large_cancel / max(len(cancelled), 1)

    # Deep cancel ratio: cancelled orders placed > 3 ticks from mid
    n_deep_cancel = sum(1 for o in cancelled if o.distance_from_mid > 3.0)
    deep_cancel_ratio = n_deep_cancel / max(len(cancelled), 1)

    # Cancel cluster score: max cancels in 500ms window / expected rate
    cancel_times = sorted([o.end_time for o in cancelled])
    window_ns = 500_000_000  # 500ms
    max_in_window = 0

    if len(cancel_times) > 1:
        # Sliding window with two-pointer
        j = 0
        for i in range(len(cancel_times)):
            while j < len(cancel_times) and cancel_times[j] - cancel_times[i] <= window_ns:
                j += 1
            count = j - i
            if count > max_in_window:
                max_in_window = count

    expected_per_window = len(cancelled) * (0.5 / 30.0)  # 500ms / 30s
    cancel_cluster_score = max_in_window / max(expected_per_window, 1.0)

    # Depth flash count: placeholder (requires continuous depth tracking)
    depth_flash_count = 0.0

    return {
        'large_cancel_ratio': large_cancel_ratio,
        'deep_cancel_ratio': deep_cancel_ratio,
        'cancel_cluster_score': cancel_cluster_score,
        'depth_flash_count': depth_flash_count,
    }


def compute_flow_features(tracker: OrderStateTracker, T_ns: int) -> Dict[str, float]:
    """Compute 5 flow & aggression features at time T_ns.

    Uses trade events from OrderStateTracker with MBO aggressor side.
    Optimized: single fetch of 5m window, derive 30s via filtering.
    """

    # --- VPIN over 5 minutes ---
    since_5m = T_ns - int(300e9)
    trades_5m = tracker.get_recent_trades(since_5m)

    buy_vol_5m = sum(t[1] for t in trades_5m if t[0] == SIDE_BID)
    sell_vol_5m = sum(t[1] for t in trades_5m if t[0] == SIDE_ASK)
    total_vol_5m = buy_vol_5m + sell_vol_5m
    vpin_mbo = abs(buy_vol_5m - sell_vol_5m) / max(total_vol_5m, 1)

    # --- 30s aggression ratios (filter from 5m fetch) ---
    since_30s = T_ns - int(30e9)
    trades_30s = [t for t in trades_5m if t[2] >= since_30s]

    buy_vol_30s = sum(t[1] for t in trades_30s if t[0] == SIDE_BID)
    sell_vol_30s = sum(t[1] for t in trades_30s if t[0] == SIDE_ASK)
    vol_30s = buy_vol_30s + sell_vol_30s

    aggressive_buy_ratio = buy_vol_30s / max(vol_30s, 1)
    aggressive_sell_ratio = sell_vol_30s / max(vol_30s, 1)

    # --- Aggression persistence: correlation of signed flow between two halves ---
    mid_point = T_ns - int(15e9)
    recent = [t for t in trades_30s if t[2] >= mid_point]
    older = [t for t in trades_30s if t[2] < mid_point]

    def signed_flow(trades):
        return sum(t[1] * (1 if t[0] == SIDE_BID else -1) for t in trades)

    flow_recent = signed_flow(recent)
    flow_older = signed_flow(older)

    norm = max(abs(flow_recent), abs(flow_older), 1)
    aggression_persistence = (flow_recent * flow_older) / (norm * norm)

    # --- Large trade fraction ---
    trade_sizes = [t[1] for t in trades_30s]
    if trade_sizes:
        median_trade_size = float(np.median(trade_sizes))
        n_large = sum(1 for s in trade_sizes if s > 5 * max(median_trade_size, 1))
        large_trade_fraction = n_large / len(trade_sizes)
    else:
        large_trade_fraction = 0.0

    return {
        'vpin_mbo': vpin_mbo,
        'aggressive_buy_ratio': aggressive_buy_ratio,
        'aggressive_sell_ratio': aggressive_sell_ratio,
        'aggression_persistence': aggression_persistence,
        'large_trade_fraction': large_trade_fraction,
    }


class BookSnapshotBuffer:
    """Ring buffer of BBO snapshots for MM features."""

    def __init__(self, maxlen: int = 50_000):
        self._data: deque = deque(maxlen=maxlen)
        self._prev_quote_refresh_rate: float = 0.0

    def append(self, ts_ns: int, best_bid: float, best_ask: float,
               bid_depth_top3: float, ask_depth_top3: float):
        self._data.append((ts_ns, best_bid, best_ask, bid_depth_top3, ask_depth_top3))

    def get_since(self, since_ns: int) -> list:
        result = []
        for s in reversed(self._data):
            if s[0] < since_ns:
                break
            result.append(s)
        result.reverse()
        return result

    def update_prev_rate(self, rate: float):
        self._prev_quote_refresh_rate = rate

    @property
    def prev_rate(self) -> float:
        return self._prev_quote_refresh_rate


def compute_mm_features(tracker: OrderStateTracker, T_ns: int,
                         book_snapshots: BookSnapshotBuffer) -> Dict[str, float]:
    """Compute 5 market maker activity features at time T_ns."""

    since_10s = T_ns - int(10e9)
    since_30s = T_ns - int(30e9)

    # --- Quote refresh rate: completed orders at BBO per second, 10s window ---
    c10 = tracker.get_recent_completed(since_10s)
    adds_at_bbo = sum(1 for o in c10 if o.distance_from_mid <= 1.0)
    quote_refresh_rate = adds_at_bbo / 10.0

    # --- Quote refresh rate change: current / previous (5min ago) ---
    prev_rate = book_snapshots.prev_rate
    if prev_rate > 0:
        quote_refresh_rate_change = quote_refresh_rate / prev_rate
    else:
        quote_refresh_rate_change = 1.0
    book_snapshots.update_prev_rate(quote_refresh_rate)

    # --- Spread widening velocity & depth depletion from snapshots ---
    snaps_10s = book_snapshots.get_since(since_10s)
    snaps_30s = book_snapshots.get_since(since_30s)

    if len(snaps_10s) >= 2:
        spreads = [(s[2] - s[1]) / TICK_SIZE for s in snaps_10s]
        dt_s = max((snaps_10s[-1][0] - snaps_10s[0][0]) / 1e9, 0.1)
        spread_widening_velocity = (spreads[-1] - spreads[0]) / dt_s
    else:
        spread_widening_velocity = 0.0

    if len(snaps_10s) >= 2:
        depth_start = snaps_10s[0][3] + snaps_10s[0][4]
        depth_end = snaps_10s[-1][3] + snaps_10s[-1][4]
        dt_s = max((snaps_10s[-1][0] - snaps_10s[0][0]) / 1e9, 0.1)
        depth_depletion_rate = (depth_end - depth_start) / dt_s
    else:
        depth_depletion_rate = 0.0

    # --- BBO presence ratio: fraction of 30s with spread <= 2 ticks ---
    if snaps_30s:
        n_with_bbo = sum(1 for s in snaps_30s if (s[2] - s[1]) / TICK_SIZE <= 2.0)
        bbo_presence_ratio = n_with_bbo / len(snaps_30s)
    else:
        bbo_presence_ratio = 1.0

    return {
        'quote_refresh_rate': quote_refresh_rate,
        'quote_refresh_rate_change': quote_refresh_rate_change,
        'spread_widening_velocity': spread_widening_velocity,
        'depth_depletion_rate': depth_depletion_rate,
        'bbo_presence_ratio': bbo_presence_ratio,
    }


def compute_all_features(tracker: OrderStateTracker, T_ns: int,
                          book_snapshots: BookSnapshotBuffer) -> Dict[str, float]:
    """Compute all 30 features at time T_ns."""
    row = {}
    row.update(compute_lifecycle_features(tracker, T_ns))
    row.update(compute_iceberg_features(tracker, T_ns))
    row.update(compute_spoofing_features(tracker, T_ns))
    row.update(compute_flow_features(tracker, T_ns))
    row.update(compute_mm_features(tracker, T_ns, book_snapshots))
    return row
