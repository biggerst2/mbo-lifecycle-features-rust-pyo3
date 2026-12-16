"""
Actor features A2 built from stable A1 actor types.

For each stable actor type, compute at 1s cadence:
  - active_now: >=5 completed orders in last 30s
  - net_flow_30s: signed buy-sell original-size flow over last 30s
  - activation_change: active now, but not in the 30s window ending 5m ago
  - intensity: current orders/s relative to historical baseline
  - size_anomaly: current mean size relative to 20-day historical mean size

Aggregates:
  - n_active_actor_types
  - hhi_actor_flow
  - mm_withdrawal_score

Historical baselines use a rolling 20-day window of prior days when available.
If a cluster has no prior history yet, bootstrap falls back to the current day's
daily summary for that cluster; if the cluster is unseen even there, size falls
back to the A1 centroid size and rate to a small positive floor.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import gc
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(".")
sys.path.insert(0, str(ROOT / "nq_ts_rl_work"))

from src.features.book import OrderBook
from src.features.mbo_parser import (
    ACT_ADD,
    ACT_CANCEL,
    ACT_FILL,
    ACT_MODIFY,
    ACT_RESET,
    ACT_TRADE,
    EVENT_DTYPE,
    PRICE_SCALE,
    SIDE_ASK,
    SIDE_BID,
    SIDE_NONE,
    get_instrument_id_for_contract,
    get_rth_bounds_ns,
)

from .order_state_tracker import CompletedOrder, OrderStateTracker
from .process_day import load_day_chunked

logger = logging.getLogger(__name__)

CLUSTER_RESULTS_PATH = ROOT / "results" / "2026-03-31_task1_actor_clustering.json"
CENTROIDS_PATH = ROOT / "nq_mbo_features" / "output" / "actor_centroids.npz"
PROCESSED_DIR = ROOT / "nq_ts_rl_work" / "data" / "processed_v3"
DEFAULT_OUTPUT_DIR = ROOT / "nq_mbo_features" / "output" / "actor_features_a2"
MONTHLY_FILES = {
    "2025-09": ROOT / "NQ_MBO_2025-09.dbn.zst",
    "2025-10": ROOT / "NQ_MBO_2025-10.dbn.zst",
    "2025-11": ROOT / "NQ_MBO_2025-11.dbn.zst",
    "2025-12": ROOT / "NQ_MBO_2025-12.dbn.zst",
    "2026-01": ROOT / "NQ_MBO_2026-01.dbn.zst",
    "2026-02": ROOT / "NQ_MBO_2026-02.dbn.zst",
}

NS_PER_SEC = 1_000_000_000
ACTIVE_THRESHOLD_30S = 5
ROLLING_WINDOW_SECONDS = 30
ACTIVATION_LOOKBACK_SECONDS = 300
BASELINE_WINDOW_DAYS = 20
RATE_FLOOR = 1.0 / 300.0  # one order per 5 minutes
_ACTION_MAP = {b"A": ACT_ADD, b"C": ACT_CANCEL, b"M": ACT_MODIFY, b"T": ACT_TRADE, b"F": ACT_FILL, b"R": ACT_RESET}
_SIDE_MAP = {b"B": SIDE_BID, b"A": SIDE_ASK, b"N": SIDE_NONE}


@dataclass(frozen=True)
class ActorClusterArtifacts:
    stable_ids: np.ndarray
    stable_profiles: list[str]
    stable_size_priors: np.ndarray
    stable_fill_priors: np.ndarray
    stable_distance_priors: np.ndarray
    all_centroids_transformed: np.ndarray
    all_centroids_scaled: np.ndarray
    all_centroid_sq_norms: np.ndarray
    scaler_mean: np.ndarray
    scaler_scale: np.ndarray
    stable_map: dict[int, int]
    global_to_stable: np.ndarray
    mm_proxy_indices: np.ndarray
    mm_proxy_cluster_ids: list[int]


def _load_cluster_results() -> dict:
    with CLUSTER_RESULTS_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)["kmeans"]


def _transform_centroid_from_json(cluster_row: dict) -> np.ndarray:
    raw = cluster_row["centroid_day1_raw"]
    return np.asarray(
        [
            np.log1p(max(raw["order_size"], 0.0)),
            np.log1p(max(raw["lifetime_s"], 0.0)),
            raw["n_modifications"],
            raw["fill_fraction"],
            np.log1p(max(raw["distance_from_mid_ticks"], 0.0)),
        ],
        dtype=np.float32,
    )


def load_actor_cluster_artifacts() -> ActorClusterArtifacts:
    """Load A1 stable actor artifacts needed for A2 classification."""
    kmeans = _load_cluster_results()
    centroids_npz = np.load(CENTROIDS_PATH)

    stable_ids = centroids_npz["stable_ids"].astype(np.int32)
    scaler_mean = centroids_npz["scaler_mean"].astype(np.float32)
    scaler_scale = centroids_npz["scaler_scale"].astype(np.float32)

    clusters = sorted(kmeans["clusters"], key=lambda row: row["cluster_id"])
    all_centroids_transformed = np.asarray(
        [_transform_centroid_from_json(row) for row in clusters], dtype=np.float32
    )
    stable_profiles = [clusters[int(cid)]["profile"] for cid in stable_ids]
    stable_size_priors = np.asarray(
        [clusters[int(cid)]["centroid_day1_raw"]["order_size"] for cid in stable_ids],
        dtype=np.float32,
    )
    stable_fill_priors = np.asarray(
        [clusters[int(cid)]["centroid_day1_raw"]["fill_fraction"] for cid in stable_ids],
        dtype=np.float32,
    )
    stable_distance_priors = np.asarray(
        [clusters[int(cid)]["centroid_day1_raw"]["distance_from_mid_ticks"] for cid in stable_ids],
        dtype=np.float32,
    )

    stable_map = {int(cluster_id): idx for idx, cluster_id in enumerate(stable_ids.tolist())}

    mm_mask = (stable_distance_priors <= 3.5) & (stable_fill_priors >= 0.4)
    mm_proxy_indices = np.flatnonzero(mm_mask).astype(np.int32)
    if len(mm_proxy_indices) == 0:
        mm_proxy_indices = np.flatnonzero(stable_fill_priors >= 0.4).astype(np.int32)
    mm_proxy_cluster_ids = [int(stable_ids[idx]) for idx in mm_proxy_indices.tolist()]
    all_centroids_scaled = (all_centroids_transformed - scaler_mean) / np.clip(scaler_scale, 1e-8, None)
    global_to_stable = np.full(all_centroids_scaled.shape[0], -1, dtype=np.int16)
    for stable_idx, cluster_id in enumerate(stable_ids.tolist()):
        global_to_stable[int(cluster_id)] = stable_idx

    return ActorClusterArtifacts(
        stable_ids=stable_ids,
        stable_profiles=stable_profiles,
        stable_size_priors=stable_size_priors,
        stable_fill_priors=stable_fill_priors,
        stable_distance_priors=stable_distance_priors,
        all_centroids_transformed=all_centroids_transformed,
        all_centroids_scaled=all_centroids_scaled.astype(np.float32),
        all_centroid_sq_norms=np.sum(np.square(all_centroids_scaled), axis=1).astype(np.float32),
        scaler_mean=scaler_mean,
        scaler_scale=np.clip(scaler_scale, 1e-8, None),
        stable_map=stable_map,
        global_to_stable=global_to_stable,
        mm_proxy_indices=mm_proxy_indices,
        mm_proxy_cluster_ids=mm_proxy_cluster_ids,
    )


def get_actor_feature_names(stable_ids: np.ndarray) -> list[str]:
    names: list[str] = []
    for cluster_id in stable_ids.tolist():
        prefix = f"actor_{int(cluster_id):02d}"
        names.extend(
            [
                f"{prefix}_active_now",
                f"{prefix}_net_flow_30s",
                f"{prefix}_activation_change",
                f"{prefix}_intensity",
                f"{prefix}_size_anomaly",
            ]
        )
    names.extend(
        [
            "n_active_actor_types",
            "hhi_actor_flow",
            "mm_withdrawal_score",
        ]
    )
    return names


def _completed_order_features(order: CompletedOrder) -> np.ndarray:
    return np.asarray(
        [
            np.log1p(max(order.original_size, 0)),
            np.log1p(max(order.lifetime_ns / 1e9, 0.0)),
            order.n_modifications,
            order.filled_fraction,
            np.log1p(max(order.distance_from_mid, 0.0)),
        ],
        dtype=np.float32,
    )


def assign_stable_cluster(order: CompletedOrder, artifacts: ActorClusterArtifacts) -> int:
    """Assign a completed order to nearest day-1 cluster, then keep stable ones."""
    feat = _completed_order_features(order)
    feat_scaled = (feat - artifacts.scaler_mean) / artifacts.scaler_scale
    nearest_global = int(np.argmin(np.linalg.norm(artifacts.all_centroids_scaled - feat_scaled, axis=1)))
    return artifacts.stable_map.get(nearest_global, -1)


def _rolling_sum(arr: np.ndarray, window: int) -> np.ndarray:
    arr64 = arr.astype(np.float64, copy=False)
    csum = np.cumsum(arr64, axis=1)
    out = csum.copy()
    out[:, window:] = csum[:, window:] - csum[:, :-window]
    return out


def _safe_divide(numer: np.ndarray, denom: np.ndarray, default: float = 0.0) -> np.ndarray:
    out = np.full_like(numer, default, dtype=np.float64)
    np.divide(numer, denom, out=out, where=denom > 1e-12)
    return out


def _day_bounds(date_str: str) -> tuple[int, int]:
    dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt.timestamp() * 1e9)
    rth_start_off, rth_end_off = get_rth_bounds_ns(date_str)
    return midnight_ns + rth_start_off, midnight_ns + rth_end_off


def _utc_day_bounds(date_str: str) -> tuple[int, int]:
    dt = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    day_start_ns = int(dt.timestamp() * 1e9)
    return day_start_ns, day_start_ns + 24 * 60 * 60 * NS_PER_SEC


def _load_month_events(ym: str) -> np.ndarray:
    import databento as db

    month_path = MONTHLY_FILES[ym]
    logger.info("Loading month %s from %s", ym, month_path.name)
    store = db.DBNStore.from_file(month_path)
    raw = store.to_ndarray()

    events = np.zeros(len(raw), dtype=EVENT_DTYPE)
    ts_raw = raw["ts_event"]
    if ts_raw.dtype.kind == "M":
        events["ts_event"] = ts_raw.astype("datetime64[ns]").astype(np.int64)
    else:
        events["ts_event"] = ts_raw.astype(np.int64)

    act_raw = raw["action"]
    if act_raw.dtype.kind == "S":
        for char, code in _ACTION_MAP.items():
            events["action"][act_raw == char] = code
    else:
        events["action"][act_raw == 65] = ACT_ADD
        events["action"][act_raw == 67] = ACT_CANCEL
        events["action"][act_raw == 77] = ACT_MODIFY
        events["action"][act_raw == 84] = ACT_TRADE
        events["action"][act_raw == 70] = ACT_FILL
        events["action"][act_raw == 82] = ACT_RESET

    side_raw = raw["side"]
    if side_raw.dtype.kind == "S":
        for char, code in _SIDE_MAP.items():
            events["side"][side_raw == char] = code
    else:
        events["side"][side_raw == 66] = SIDE_BID
        events["side"][side_raw == 65] = SIDE_ASK
        events["side"][side_raw == 78] = SIDE_NONE

    events["price"] = raw["price"].astype(np.float64) / PRICE_SCALE
    events["size"] = raw["size"].astype(np.int32)
    events["order_id"] = raw["order_id"].astype(np.uint64)
    events["instrument_id"] = raw["instrument_id"].astype(np.uint32)

    is_trade = (events["action"] == ACT_TRADE) | (events["action"] == ACT_FILL)
    events["flags"][is_trade] = 1
    events.sort(order="ts_event")
    return events


def _collect_day_actor_buckets_from_events(
    date_str: str,
    events: np.ndarray,
    artifacts: ActorClusterArtifacts,
) -> dict | None:
    t0 = time.time()
    if events is None or len(events) == 0:
        logger.warning("%s: no day events provided", date_str)
        return None


    front_inst = get_instrument_id_for_contract(events)
    if front_inst is not None:
        events = events[events["instrument_id"] == front_inst]

    rth_start, rth_end = _day_bounds(date_str)
    n_seconds = int((rth_end - rth_start) // NS_PER_SEC)
    n_clusters = len(artifacts.stable_ids)

    count_buckets = np.zeros((n_clusters, n_seconds), dtype=np.int32)
    flow_buckets = np.zeros((n_clusters, n_seconds), dtype=np.float32)
    size_buckets = np.zeros((n_clusters, n_seconds), dtype=np.float64)
    daily_counts = np.zeros(n_clusters, dtype=np.int64)
    daily_size_sums = np.zeros(n_clusters, dtype=np.float64)

    tracker = OrderStateTracker(completed_buffer_size=500_000)
    book = OrderBook(n_levels=5)

    n_completed_total = 0
    n_completed_stable = 0
    batch_size = 200_000
    feat_cols = [[] for _ in range(5)]
    batch_end_times: list[int] = []
    batch_sides: list[int] = []
    batch_sizes: list[float] = []

    def flush_batch() -> None:
        nonlocal n_completed_stable
        if not batch_end_times:
            return

        n_batch = len(batch_end_times)
        feats = np.empty((n_batch, 5), dtype=np.float32)
        for j in range(5):
            feats[:, j] = feat_cols[j]

        feats_scaled = (feats - artifacts.scaler_mean) / artifacts.scaler_scale
        x_sq = np.sum(np.square(feats_scaled), axis=1, keepdims=True)
        dists = x_sq + artifacts.all_centroid_sq_norms[None, :] - 2.0 * (feats_scaled @ artifacts.all_centroids_scaled.T)
        nearest_global = np.argmin(dists, axis=1)
        stable_idx = artifacts.global_to_stable[nearest_global]
        valid = stable_idx >= 0

        if np.any(valid):
            stable_idx_valid = stable_idx[valid].astype(np.int64, copy=False)
            end_times = np.asarray(batch_end_times, dtype=np.int64)[valid]
            sec_idx = ((end_times - day_data_start_ns) // NS_PER_SEC).astype(np.int64, copy=False)
            sides = np.asarray(batch_sides, dtype=np.int8)[valid]
            sizes = np.asarray(batch_sizes, dtype=np.float32)[valid]

            flow_vals = sizes.copy()
            flow_vals[sides == SIDE_ASK] *= -1.0
            flow_vals[(sides != SIDE_ASK) & (sides != SIDE_BID)] = 0.0

            np.add.at(count_buckets, (stable_idx_valid, sec_idx), 1)
            np.add.at(flow_buckets, (stable_idx_valid, sec_idx), flow_vals)
            np.add.at(size_buckets, (stable_idx_valid, sec_idx), sizes)
            np.add.at(daily_counts, stable_idx_valid, 1)
            np.add.at(daily_size_sums, stable_idx_valid, sizes.astype(np.float64))
            n_completed_stable += int(valid.sum())

        for col in feat_cols:
            col.clear()
        batch_end_times.clear()
        batch_sides.clear()
        batch_sizes.clear()

    day_data_start_ns = rth_start
    for i in range(len(events)):
        action = int(events[i]["action"])
        side = int(events[i]["side"])
        price = float(events[i]["price"])
        size = int(events[i]["size"])
        order_id = int(events[i]["order_id"])
        ts = int(events[i]["ts_event"])

        if price <= 0 or action == ACT_RESET:
            if action == ACT_RESET:
                book.reset()
            continue

        bb, _bbs, ba, _bas = book.process_event(action, side, price, size, order_id)
        if bb > 0 and ba > 0:
            tracker.update_bbo(bb, ba)

        completed = tracker.process_event(order_id, action, side, price, size, ts)
        if completed is None:
            continue

        n_completed_total += 1
        if completed.end_time < rth_start or completed.end_time >= rth_end:
            continue

        batch_end_times.append(int(completed.end_time))
        batch_sides.append(int(completed.side))
        batch_sizes.append(float(completed.original_size))
        batch_size_safe = max(float(completed.original_size), 0.0)
        batch_lifetime = max(float(completed.lifetime_ns) / 1e9, 0.0)
        batch_distance = max(float(completed.distance_from_mid), 0.0)
        feat_cols[0].append(np.log1p(batch_size_safe))
        feat_cols[1].append(np.log1p(batch_lifetime))
        feat_cols[2].append(float(completed.n_modifications))
        feat_cols[3].append(float(completed.filled_fraction))
        feat_cols[4].append(np.log1p(batch_distance))

        if len(batch_end_times) >= batch_size:
            flush_batch()

    flush_batch()


    elapsed = time.time() - t0
    logger.info(
        "%s: %d stable-assigned completions from %d total completed orders in %.1fs",
        date_str,
        n_completed_stable,
        n_completed_total,
        elapsed,
    )
    return {
        "date": date_str,
        "rth_start_ns": rth_start,
        "rth_end_ns": rth_end,
        "rth_seconds": n_seconds,
        "count_buckets": count_buckets,
        "flow_buckets": flow_buckets,
        "size_buckets": size_buckets,
        "daily_counts": daily_counts,
        "daily_size_sums": daily_size_sums,
        "stable_completed_orders": int(n_completed_stable),
        "total_completed_orders": int(n_completed_total),
    }


def _collect_day_actor_buckets(date_str: str, artifacts: ActorClusterArtifacts) -> dict | None:
    events = load_day_chunked(date_str)
    return _collect_day_actor_buckets_from_events(date_str, events, artifacts)


def _make_baselines(
    history_counts_sum: np.ndarray,
    history_size_sum: np.ndarray,
    history_total_seconds: int,
    current_daily_counts: np.ndarray,
    current_daily_size_sums: np.ndarray,
    artifacts: ActorClusterArtifacts,
) -> tuple[np.ndarray, np.ndarray]:
    history_rate = np.zeros_like(history_counts_sum, dtype=np.float64)
    if history_total_seconds > 0:
        history_rate = history_counts_sum.astype(np.float64) / float(history_total_seconds)

    current_rate = np.zeros_like(history_counts_sum, dtype=np.float64)
    current_rate = current_daily_counts.astype(np.float64) / float(max(1, 23_400))

    baseline_rate = np.where(history_counts_sum > 0, history_rate, current_rate)
    baseline_rate = np.where(baseline_rate > 0, baseline_rate, RATE_FLOOR)

    history_mean_size = artifacts.stable_size_priors.astype(np.float64).copy()
    np.divide(
        history_size_sum,
        history_counts_sum,
        out=history_mean_size,
        where=history_counts_sum > 0,
    )

    current_mean_size = artifacts.stable_size_priors.astype(np.float64).copy()
    np.divide(
        current_daily_size_sums,
        current_daily_counts,
        out=current_mean_size,
        where=current_daily_counts > 0,
    )

    baseline_size = np.where(history_counts_sum > 0, history_mean_size, current_mean_size)
    baseline_size = np.where(baseline_size > 0, baseline_size, artifacts.stable_size_priors)
    return baseline_rate.astype(np.float64), baseline_size.astype(np.float64)


def _build_day_dataframe(
    day_data: dict,
    artifacts: ActorClusterArtifacts,
    baseline_rate: np.ndarray,
    baseline_size: np.ndarray,
) -> pd.DataFrame:
    count_roll = _rolling_sum(day_data["count_buckets"], ROLLING_WINDOW_SECONDS)
    flow_roll = _rolling_sum(day_data["flow_buckets"], ROLLING_WINDOW_SECONDS)
    size_roll = _rolling_sum(day_data["size_buckets"], ROLLING_WINDOW_SECONDS)

    tick_seconds = np.arange(60, day_data["rth_seconds"], dtype=np.int32)
    count30 = count_roll[:, tick_seconds]
    flow30 = flow_roll[:, tick_seconds]
    size30 = size_roll[:, tick_seconds]

    prev_idx = tick_seconds - ACTIVATION_LOOKBACK_SECONDS
    prev_count30 = np.zeros_like(count30)
    valid_prev = prev_idx >= 0
    if np.any(valid_prev):
        prev_count30[:, valid_prev] = count_roll[:, prev_idx[valid_prev]]

    active_now = (count30 >= ACTIVE_THRESHOLD_30S).astype(np.float32)
    active_prev = (prev_count30 >= ACTIVE_THRESHOLD_30S)
    activation_change = (active_now > 0) & (~active_prev)
    current_rate = count30.astype(np.float64) / float(ROLLING_WINDOW_SECONDS)

    intensity = _safe_divide(current_rate, baseline_rate[:, None], default=0.0)
    mean_size30 = _safe_divide(size30, count30.astype(np.float64), default=0.0)
    size_anomaly = _safe_divide(mean_size30, baseline_size[:, None], default=0.0)

    n_active = active_now.sum(axis=0).astype(np.float32)
    abs_flow = np.abs(flow30)
    total_abs_flow = abs_flow.sum(axis=0)
    flow_share = np.zeros_like(abs_flow, dtype=np.float64)
    np.divide(abs_flow, total_abs_flow[None, :], out=flow_share, where=total_abs_flow[None, :] > 1e-12)
    hhi_actor_flow = (flow_share ** 2).sum(axis=0).astype(np.float32)

    mm_current_rate = current_rate[artifacts.mm_proxy_indices].sum(axis=0) if len(artifacts.mm_proxy_indices) else np.zeros_like(n_active, dtype=np.float64)
    mm_baseline_rate = float(baseline_rate[artifacts.mm_proxy_indices].sum()) if len(artifacts.mm_proxy_indices) else 0.0
    if mm_baseline_rate > 1e-12:
        mm_withdrawal_score = (1.0 - mm_current_rate / mm_baseline_rate).astype(np.float32)
    else:
        mm_withdrawal_score = np.zeros_like(n_active, dtype=np.float32)

    timestamps = day_data["rth_start_ns"] + tick_seconds.astype(np.int64) * NS_PER_SEC

    data: dict[str, np.ndarray] = {"timestamp_ns": timestamps}
    for idx, cluster_id in enumerate(artifacts.stable_ids.tolist()):
        prefix = f"actor_{int(cluster_id):02d}"
        data[f"{prefix}_active_now"] = active_now[idx].astype(np.float32)
        data[f"{prefix}_net_flow_30s"] = flow30[idx].astype(np.float32)
        data[f"{prefix}_activation_change"] = activation_change[idx].astype(np.float32)
        data[f"{prefix}_intensity"] = intensity[idx].astype(np.float32)
        data[f"{prefix}_size_anomaly"] = size_anomaly[idx].astype(np.float32)

    data["n_active_actor_types"] = n_active
    data["hhi_actor_flow"] = hhi_actor_flow
    data["mm_withdrawal_score"] = mm_withdrawal_score

    df = pd.DataFrame(data)
    return df


def process_actor_day(
    date_str: str,
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    artifacts: ActorClusterArtifacts | None = None,
    baseline_rate: np.ndarray | None = None,
    baseline_size: np.ndarray | None = None,
) -> tuple[pd.DataFrame | None, dict | None]:
    artifacts = artifacts or load_actor_cluster_artifacts()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    day_data = _collect_day_actor_buckets(date_str, artifacts)
    if day_data is None:
        return None, None

    if baseline_rate is None or baseline_size is None:
        baseline_rate, baseline_size = _make_baselines(
            history_counts_sum=np.zeros(len(artifacts.stable_ids), dtype=np.float64),
            history_size_sum=np.zeros(len(artifacts.stable_ids), dtype=np.float64),
            history_total_seconds=0,
            current_daily_counts=day_data["daily_counts"],
            current_daily_size_sums=day_data["daily_size_sums"],
            artifacts=artifacts,
        )

    df = _build_day_dataframe(day_data, artifacts, baseline_rate, baseline_size)
    out_path = output_dir / f"actor_features_{date_str}.parquet"
    df.to_parquet(out_path, index=False)

    summary = {
        "date": date_str,
        "rows": int(len(df)),
        "stable_completed_orders": int(day_data["stable_completed_orders"]),
        "total_completed_orders": int(day_data["total_completed_orders"]),
        "baseline_rate_mean": float(np.mean(baseline_rate)),
        "baseline_size_mean": float(np.mean(baseline_size)),
        "output_path": str(out_path),
    }
    return df, summary


def process_all_days(
    output_dir: Path | str = DEFAULT_OUTPUT_DIR,
    artifacts: ActorClusterArtifacts | None = None,
    dates: list[str] | None = None,
    loader_mode: str = "day",
    skip_existing: bool = False,
) -> dict:
    artifacts = artifacts or load_actor_cluster_artifacts()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dates = sorted(dates or [p.stem for p in PROCESSED_DIR.glob("*.npz")])
    history: deque[tuple[np.ndarray, np.ndarray, int]] = deque()
    history_counts_sum = np.zeros(len(artifacts.stable_ids), dtype=np.float64)
    history_size_sum = np.zeros(len(artifacts.stable_ids), dtype=np.float64)
    history_total_seconds = 0

    day_summaries = []

    logger.info("Processing actor features for %d days", len(dates))

    def consume_day(date_str: str, day_data: dict | None) -> None:
        nonlocal history_counts_sum, history_size_sum, history_total_seconds
        if day_data is None:
            day_summaries.append({"date": date_str, "status": "missing"})
            return

        baseline_rate, baseline_size = _make_baselines(
            history_counts_sum=history_counts_sum,
            history_size_sum=history_size_sum,
            history_total_seconds=history_total_seconds,
            current_daily_counts=day_data["daily_counts"],
            current_daily_size_sums=day_data["daily_size_sums"],
            artifacts=artifacts,
        )

        df = _build_day_dataframe(day_data, artifacts, baseline_rate, baseline_size)
        df.to_parquet(out_path, index=False)

        day_summaries.append(
            {
                "date": date_str,
                "status": "ok",
                "rows": int(len(df)),
                "stable_completed_orders": int(day_data["stable_completed_orders"]),
                "total_completed_orders": int(day_data["total_completed_orders"]),
                "baseline_window_days": int(len(history)),
                "output_path": str(out_path),
            }
        )

        new_counts = day_data["daily_counts"].astype(np.float64)
        new_sizes = day_data["daily_size_sums"].astype(np.float64)
        new_seconds = int(day_data["rth_seconds"])
        history.append((new_counts, new_sizes, new_seconds))
        history_counts_sum += new_counts
        history_size_sum += new_sizes
        history_total_seconds += new_seconds

        while len(history) > BASELINE_WINDOW_DAYS:
            old_counts, old_sizes, old_seconds = history.popleft()
            history_counts_sum -= old_counts
            history_size_sum -= old_sizes
            history_total_seconds -= old_seconds

    if loader_mode == "month":
        dates_by_month: dict[str, list[str]] = {}
        for date_str in dates:
            dates_by_month.setdefault(f"{date_str[:4]}-{date_str[4:6]}", []).append(date_str)

        global_idx = 0
        for ym in sorted(dates_by_month):
            month_events = _load_month_events(ym)
            month_ts = month_events["ts_event"]
            month_dates = dates_by_month[ym]

            for date_str in month_dates:
                global_idx += 1
                logger.info("[%d/%d] %s", global_idx, len(dates), date_str)
                out_path = output_dir / f"actor_features_{date_str}.parquet"
                if skip_existing and out_path.exists():
                    logger.info("%s: existing parquet found, skip recompute", date_str)
                    day_summaries.append(
                        {
                            "date": date_str,
                            "status": "skipped_existing",
                            "output_path": str(out_path),
                        }
                    )
                    continue
                day_start_ns, day_end_ns = _utc_day_bounds(date_str)
                lo = int(np.searchsorted(month_ts, day_start_ns, side="left"))
                hi = int(np.searchsorted(month_ts, day_end_ns, side="left"))
                day_events = month_events[lo:hi]
                consume_day(date_str, _collect_day_actor_buckets_from_events(date_str, day_events, artifacts))

            del month_events
            gc.collect()
    else:
        for idx, date_str in enumerate(dates, start=1):
            logger.info("[%d/%d] %s", idx, len(dates), date_str)
            out_path = output_dir / f"actor_features_{date_str}.parquet"
            if skip_existing and out_path.exists():
                logger.info("%s: existing parquet found, skip recompute", date_str)
                day_summaries.append(
                    {
                        "date": date_str,
                        "status": "skipped_existing",
                        "output_path": str(out_path),
                    }
                )
                continue
            consume_day(date_str, _collect_day_actor_buckets(date_str, artifacts))

    row_counts = [row["rows"] for row in day_summaries if row.get("status") == "ok"]
    return {
        "n_days": len(dates),
        "n_days_ok": int(sum(row.get("status") == "ok" for row in day_summaries)),
        "row_count_min": int(min(row_counts)) if row_counts else 0,
        "row_count_median": float(np.median(row_counts)) if row_counts else 0.0,
        "row_count_max": int(max(row_counts)) if row_counts else 0,
        "day_summaries": day_summaries,
        "output_dir": str(output_dir),
        "stable_cluster_ids": artifacts.stable_ids.tolist(),
        "mm_proxy_cluster_ids": artifacts.mm_proxy_cluster_ids,
    }


def align_actor_features_to_timestamps(
    actor_df: pd.DataFrame,
    sample_timestamps_ns: np.ndarray,
    actor_feature_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    actor_ts = actor_df["timestamp_ns"].to_numpy()
    actor_values = actor_df[actor_feature_names].to_numpy(dtype=np.float64)

    aligned = np.zeros((len(sample_timestamps_ns), len(actor_feature_names)), dtype=np.float64)
    matched = np.zeros(len(sample_timestamps_ns), dtype=bool)

    for i, ts in enumerate(sample_timestamps_ns):
        idx = int(np.searchsorted(actor_ts, ts))
        best_idx = -1
        best_delta = None
        if idx < len(actor_ts):
            delta = abs(int(actor_ts[idx]) - int(ts))
            if delta <= NS_PER_SEC:
                best_idx = idx
                best_delta = delta
        if idx > 0:
            delta = abs(int(actor_ts[idx - 1]) - int(ts))
            if delta <= NS_PER_SEC and (best_delta is None or delta < best_delta):
                best_idx = idx - 1
                best_delta = delta
        if best_idx >= 0:
            aligned[i] = actor_values[best_idx]
            matched[i] = True

    return aligned, matched


def compute_actor_yupfix_correlations(
    actor_dir: Path | str = DEFAULT_OUTPUT_DIR,
    artifacts: ActorClusterArtifacts | None = None,
) -> dict:
    artifacts = artifacts or load_actor_cluster_artifacts()
    actor_dir = Path(actor_dir)
    actor_feature_names = get_actor_feature_names(artifacts.stable_ids)

    sum_x = np.zeros(len(actor_feature_names), dtype=np.float64)
    sum_x2 = np.zeros(len(actor_feature_names), dtype=np.float64)
    sum_y = None
    sum_y2 = None
    sum_xy = None
    n_total = 0
    matched_rows_total = 0
    coverage = []
    yupfix_feature_names = None

    for npz_path in sorted(PROCESSED_DIR.glob("*.npz")):
        date_str = npz_path.stem
        actor_path = actor_dir / f"actor_features_{date_str}.parquet"
        if not actor_path.exists():
            continue

        actor_df = pd.read_parquet(actor_path)
        y = np.load(npz_path, allow_pickle=True)
        sample_ts = y["bar_ts"][y["prediction_points"]]
        yupfix = y["v3_features_sampled"].astype(np.float64)
        if yupfix_feature_names is None:
            yupfix_feature_names = y["v3_feature_names"].tolist()
            sum_y = np.zeros(len(yupfix_feature_names), dtype=np.float64)
            sum_y2 = np.zeros(len(yupfix_feature_names), dtype=np.float64)
            sum_xy = np.zeros((len(actor_feature_names), len(yupfix_feature_names)), dtype=np.float64)

        aligned_actor, matched = align_actor_features_to_timestamps(actor_df, sample_ts, actor_feature_names)
        if not np.any(matched):
            coverage.append({"date": date_str, "matched": 0, "total": int(len(sample_ts))})
            continue

        x = aligned_actor[matched]
        y_day = yupfix[matched]

        n_day = x.shape[0]
        n_total += n_day
        matched_rows_total += n_day
        coverage.append({"date": date_str, "matched": int(n_day), "total": int(len(sample_ts))})

        sum_x += x.sum(axis=0)
        sum_x2 += np.square(x).sum(axis=0)
        sum_y += y_day.sum(axis=0)
        sum_y2 += np.square(y_day).sum(axis=0)
        sum_xy += x.T @ y_day

    if n_total == 0 or yupfix_feature_names is None or sum_y is None or sum_y2 is None or sum_xy is None:
        raise RuntimeError("No aligned actor/YUPFIX samples available for correlation step")

    numerator = n_total * sum_xy - np.outer(sum_x, sum_y)
    denom_x = n_total * sum_x2 - np.square(sum_x)
    denom_y = n_total * sum_y2 - np.square(sum_y)
    denominator = np.sqrt(np.outer(np.maximum(denom_x, 0.0), np.maximum(denom_y, 0.0)))

    corr = np.zeros_like(sum_xy, dtype=np.float64)
    np.divide(numerator, denominator, out=corr, where=denominator > 1e-12)
    abs_corr = np.abs(corr)

    best_y_idx = np.argmax(abs_corr, axis=1)
    max_corr = abs_corr[np.arange(len(actor_feature_names)), best_y_idx]

    feature_rows = []
    for idx, feature_name in enumerate(actor_feature_names):
        best_idx = int(best_y_idx[idx])
        feature_rows.append(
            {
                "actor_feature": feature_name,
                "max_abs_correlation": float(max_corr[idx]),
                "closest_yupfix_feature": str(yupfix_feature_names[best_idx]),
                "signed_correlation": float(corr[idx, best_idx]),
            }
        )

    low_corr = [row for row in feature_rows if row["max_abs_correlation"] < 0.7]
    feature_rows.sort(key=lambda row: (row["max_abs_correlation"], row["actor_feature"]))

    return {
        "n_aligned_samples": int(n_total),
        "coverage": coverage,
        "actor_feature_rows": feature_rows,
        "n_actor_features_lt_0_7": int(len(low_corr)),
        "gate_pass": bool(len(low_corr) >= 3),
        "top_low_correlation_features": low_corr[:10],
        "yupfix_feature_names": yupfix_feature_names,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    artifacts = load_actor_cluster_artifacts()
    if len(sys.argv) > 1:
        process_actor_day(sys.argv[1], artifacts=artifacts)
    else:
        process_all_days(artifacts=artifacts)
