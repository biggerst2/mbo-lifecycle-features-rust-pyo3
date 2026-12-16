"""
OrderStateTracker — Processes Databento MBO events and tracks per-order lifecycle.

Tracks: Add, Cancel, Modify, Trade/Fill for each order_id.
Produces: active orders dict, completed orders deque, running stats.
Extended with iceberg detection (refill matching) for feature computation.

Uses numeric action/side codes from mbo_parser:
  ADD=0, CANCEL=1, MODIFY=2, TRADE=3, FILL=4, RESET=5
  BID=0, ASK=1, NONE=2

Performance: maintains 1-second time-bucketed indices for completed orders,
trade events, and iceberg events to enable O(window_seconds) lookups
instead of O(total_events).
"""

import bisect
import numpy as np
from collections import deque, defaultdict
from typing import Optional, List

# Action codes (matching mbo_parser.py)
ACT_ADD = 0
ACT_CANCEL = 1
ACT_MODIFY = 2
ACT_TRADE = 3
ACT_FILL = 4
ACT_RESET = 5

# Side codes
SIDE_BID = 0
SIDE_ASK = 1
SIDE_NONE = 2

# NQ tick size
TICK_SIZE = 0.25

# Nanoseconds per second (for bucket computation)
_NS_PER_SEC = 1_000_000_000


def _ts_to_bucket(ts_ns: int) -> int:
    """Convert nanosecond timestamp to 1-second bucket key."""
    return ts_ns // _NS_PER_SEC


class OrderState:
    """State for a single active order."""
    __slots__ = [
        'side', 'price', 'original_size', 'remaining_size',
        'submit_time', 'n_modifications', 'n_partial_fills',
        'total_filled', 'last_modify_time', 'distance_from_mid',
    ]

    def __init__(self, side: int, price: float, size: int,
                 submit_time: int, distance_from_mid: float):
        self.side = side
        self.price = price
        self.original_size = size
        self.remaining_size = size
        self.submit_time = submit_time
        self.n_modifications = 0
        self.n_partial_fills = 0
        self.total_filled = 0
        self.last_modify_time = submit_time
        self.distance_from_mid = distance_from_mid


class CompletedOrder:
    """Summary of a completed (cancelled or filled) order."""
    __slots__ = [
        'side', 'end_reason', 'lifetime_ns', 'original_size',
        'filled_fraction', 'n_modifications', 'n_partial_fills',
        'distance_from_mid', 'end_time', 'price',
    ]

    def __init__(self, order: OrderState, end_reason: str, end_time: int):
        self.side = order.side
        self.end_reason = end_reason  # 'cancelled' or 'filled'
        self.lifetime_ns = end_time - order.submit_time
        self.original_size = order.original_size
        self.filled_fraction = order.total_filled / max(order.original_size, 1)
        self.n_modifications = order.n_modifications
        self.n_partial_fills = order.n_partial_fills
        self.distance_from_mid = order.distance_from_mid
        self.end_time = end_time
        self.price = order.price


class IcebergEvent:
    """A detected iceberg refill event."""
    __slots__ = ['side', 'price', 'size', 'ts_event']

    def __init__(self, side: int, price: float, size: int, ts_event: int):
        self.side = side
        self.price = price
        self.size = size
        self.ts_event = ts_event


class _TimeBucketIndex:
    """
    Time-bucketed index over a deque. Maintains a dict mapping
    1-second bucket keys to lists of items, plus a sorted list of
    active bucket keys for bisect-based O(log N) start lookup.

    This allows O(log(total_buckets) + window_seconds) lookups
    instead of O(total_items).
    """
    __slots__ = ['_buckets', '_bucket_keys', '_max_age_s']

    def __init__(self, max_age_s: int = 600):
        # bucket_key -> list of items
        self._buckets: dict = defaultdict(list)
        # Sorted list of bucket keys (appended in order, pruned from front)
        self._bucket_keys: list = []
        self._max_age_s = max_age_s

    def append(self, ts_ns: int, item):
        """Add item to the bucket for ts_ns."""
        bk = _ts_to_bucket(ts_ns)
        bucket = self._buckets[bk]
        if not bucket:
            # New bucket — track the key (always appended in order)
            self._bucket_keys.append(bk)
        bucket.append(item)

    def prune(self, current_ts_ns: int):
        """Remove buckets older than max_age_s from current time."""
        cutoff_bk = _ts_to_bucket(current_ts_ns) - self._max_age_s
        # Find how many keys to remove
        idx = bisect.bisect_left(self._bucket_keys, cutoff_bk)
        if idx > 0:
            for bk in self._bucket_keys[:idx]:
                del self._buckets[bk]
            del self._bucket_keys[:idx]

    def get_since(self, since_ns: int) -> List:
        """Return all items with timestamp >= since_ns.

        Uses bisect to jump directly to the first relevant bucket,
        then iterates only the window's buckets.
        """
        since_bk = _ts_to_bucket(since_ns)
        idx = bisect.bisect_left(self._bucket_keys, since_bk)
        result = []
        keys = self._bucket_keys
        buckets = self._buckets
        for i in range(idx, len(keys)):
            result.extend(buckets[keys[i]])
        return result


class OrderStateTracker:
    """
    Processes MBO events and tracks each order_id's lifecycle.

    Produces:
    - self.active: dict[order_id -> OrderState] for active orders
    - self.completed: deque of CompletedOrder for recently completed
    - self.stats: running statistics
    - self.iceberg_events: deque of detected iceberg refill events

    Extended with iceberg detection:
    - Maintains ring buffers of recent fills and adds
    - At each new Add: checks for Fill at same price/side within 300ms

    Performance optimization:
    - Maintains 1-second time-bucketed indices for completed orders,
      trade events, and iceberg events
    - Enables O(window_seconds) lookups instead of O(total_events)
    """

    def __init__(self, completed_buffer_size: int = 200_000):
        self.active: dict = {}
        self.completed: deque = deque(maxlen=completed_buffer_size)

        # Time-bucketed indices (max 10 minutes of history)
        self._completed_index = _TimeBucketIndex(max_age_s=600)
        self._trade_index = _TimeBucketIndex(max_age_s=600)
        self._iceberg_index = _TimeBucketIndex(max_age_s=600)

        # Running counters
        self.stats = {
            'adds_bid': 0, 'adds_ask': 0,
            'cancels_bid': 0, 'cancels_ask': 0,
            'modifies_bid': 0, 'modifies_ask': 0,
            'fills_bid': 0, 'fills_ask': 0,
            'trades_total': 0,
            'events_without_add': 0,
        }

        # BBO (updated externally)
        self.best_bid: float = 0.0
        self.best_ask: float = 0.0

        # Iceberg detection ring buffers
        self._recent_fills: deque = deque(maxlen=50_000)  # (price, size, side, ts_event)
        self._recent_adds: deque = deque(maxlen=50_000)
        self.iceberg_events: deque = deque(maxlen=50_000)

        # Trade events buffer for flow features
        self.trade_events: deque = deque(maxlen=500_000)  # (side, size, ts_event, price)

        # Peak active order count (for verification)
        self._max_active: int = 0

        # Prune counter — prune indices every N events to avoid overhead
        self._event_count: int = 0
        self._last_prune_ts: int = 0

    def update_bbo(self, best_bid: float, best_ask: float):
        """Called by external book reconstruction."""
        self.best_bid = best_bid
        self.best_ask = best_ask

    def _mid_price(self) -> float:
        if self.best_bid > 0 and self.best_ask > 0:
            return (self.best_bid + self.best_ask) / 2.0
        return 0.0

    def _maybe_prune(self, ts_ns: int):
        """Prune old buckets periodically (every 10 seconds of event time)."""
        if ts_ns - self._last_prune_ts > 10 * _NS_PER_SEC:
            self._completed_index.prune(ts_ns)
            self._trade_index.prune(ts_ns)
            self._iceberg_index.prune(ts_ns)
            self._last_prune_ts = ts_ns

    def process_event(self, order_id: int, action: int, side: int,
                      price: float, size: int, ts_event: int) -> Optional[CompletedOrder]:
        """
        Process a single MBO event.

        Args:
            order_id: uint64 order identifier
            action: ACT_ADD/CANCEL/MODIFY/TRADE/FILL/RESET
            side: SIDE_BID/ASK/NONE
            price: float, real price (already converted)
            size: int, quantity
            ts_event: int, nanoseconds since epoch

        Returns:
            CompletedOrder if order completed, else None
        """
        mid = self._mid_price()

        # Periodic pruning of bucket indices
        self._maybe_prune(ts_event)

        if action == ACT_ADD:
            distance = abs(price - mid) / TICK_SIZE if mid > 0 else 0.0
            self.active[order_id] = OrderState(
                side=side, price=price, size=size,
                submit_time=ts_event, distance_from_mid=distance,
            )
            if side == SIDE_BID:
                self.stats['adds_bid'] += 1
            elif side == SIDE_ASK:
                self.stats['adds_ask'] += 1

            # Track active count
            n_active = len(self.active)
            if n_active > self._max_active:
                self._max_active = n_active

            # Iceberg: record add and check for refill match
            self._recent_adds.append((price, size, side, ts_event))
            self._check_iceberg_refill(price, size, side, ts_event)

            return None

        elif action == ACT_CANCEL:
            if order_id in self.active:
                order = self.active.pop(order_id)
                completed = CompletedOrder(order, 'cancelled', ts_event)
                self.completed.append(completed)
                self._completed_index.append(ts_event, completed)
                if order.side == SIDE_BID:
                    self.stats['cancels_bid'] += 1
                elif order.side == SIDE_ASK:
                    self.stats['cancels_ask'] += 1
                return completed
            else:
                self.stats['events_without_add'] += 1
            return None

        elif action == ACT_MODIFY:
            if order_id in self.active:
                order = self.active[order_id]
                order.price = price
                order.remaining_size = size
                order.n_modifications += 1
                order.last_modify_time = ts_event
                if order.side == SIDE_BID:
                    self.stats['modifies_bid'] += 1
                elif order.side == SIDE_ASK:
                    self.stats['modifies_ask'] += 1
            else:
                self.stats['events_without_add'] += 1
            return None

        elif action in (ACT_TRADE, ACT_FILL):
            self.stats['trades_total'] += 1

            # Record trade event for flow features
            trade_tuple = (side, size, ts_event, price)
            self.trade_events.append(trade_tuple)
            self._trade_index.append(ts_event, trade_tuple)

            if order_id in self.active:
                order = self.active[order_id]
                order.total_filled += size
                order.remaining_size = max(0, order.remaining_size - size)
                order.n_partial_fills += 1

                if order.side == SIDE_BID:
                    self.stats['fills_bid'] += 1
                elif order.side == SIDE_ASK:
                    self.stats['fills_ask'] += 1

                # Record fill for iceberg detection
                self._recent_fills.append((order.price, size, order.side, ts_event))

                if order.remaining_size <= 0:
                    self.active.pop(order_id)
                    completed = CompletedOrder(order, 'filled', ts_event)
                    self.completed.append(completed)
                    self._completed_index.append(ts_event, completed)
                    return completed
            else:
                self.stats['events_without_add'] += 1
            return None

        return None

    def _check_iceberg_refill(self, add_price: float, add_size: int,
                               add_side: int, add_ts: int):
        """
        Check if a new Add matches a recent Fill at same price/side within 300ms.
        If match found, record as iceberg refill event.

        Iceberg signature: Fill at price P, then new Add at price P,
        same side, within 300ms, similar size (±30%).
        """
        REFILL_WINDOW_NS = 300_000_000  # 300ms
        SIZE_TOLERANCE = 0.3

        for fill_price, fill_size, fill_side, fill_ts in reversed(self._recent_fills):
            dt = add_ts - fill_ts
            if dt > REFILL_WINDOW_NS:
                break
            if dt < 0:
                continue

            if (fill_side == add_side
                    and abs(fill_price - add_price) < 1e-9
                    and fill_size > 0):
                size_ratio = add_size / fill_size
                if (1.0 - SIZE_TOLERANCE) <= size_ratio <= (1.0 + SIZE_TOLERANCE):
                    ice = IcebergEvent(add_side, add_price, add_size, add_ts)
                    self.iceberg_events.append(ice)
                    self._iceberg_index.append(add_ts, ice)
                    return

    def get_recent_completed(self, since_ns: int,
                              side: Optional[int] = None) -> List[CompletedOrder]:
        """Return completed orders since given timestamp.

        Uses time-bucketed index for O(window_seconds) lookup.
        """
        items = self._completed_index.get_since(since_ns)
        if side is not None:
            return [c for c in items if c.side == side and c.end_time >= since_ns]
        return [c for c in items if c.end_time >= since_ns]

    def get_recent_trades(self, since_ns: int) -> list:
        """Return trade events since given timestamp as list of (side, size, ts, price).

        Uses time-bucketed index for O(window_seconds) lookup.
        """
        items = self._trade_index.get_since(since_ns)
        return [t for t in items if t[2] >= since_ns]

    def get_recent_icebergs(self, since_ns: int,
                             side: Optional[int] = None) -> List[IcebergEvent]:
        """Return iceberg events since given timestamp.

        Uses time-bucketed index for O(window_seconds) lookup.
        """
        items = self._iceberg_index.get_since(since_ns)
        if side is not None:
            return [e for e in items if e.side == side and e.ts_event >= since_ns]
        return [e for e in items if e.ts_event >= since_ns]

    def get_active_count(self) -> int:
        return len(self.active)

    def get_max_active(self) -> int:
        return self._max_active
