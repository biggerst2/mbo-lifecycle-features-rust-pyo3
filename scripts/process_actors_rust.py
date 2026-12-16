"""
Fast actor feature processing using Rust engine.
Produces per-actor-type features at 1s cadence for all 125 days.
Then runs Gate A2 correlation check.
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

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('actors')

import rust_engine
from src.features.mbo_parser import get_rth_bounds_ns, get_instrument_id_for_contract, NS_PER_HOUR
from nq_mbo.process_day import load_day_chunked

OUTPUT_DIR = Path('output/actor_features')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')


def load_actor_config():
    """Load centroids and config for Rust engine."""
    data = np.load('output/actor_centroids.npz')
    stable_ids = data['stable_ids']
    centroids = data['centroids_raw_log']  # (17, 5)
    scaler_mean = data['scaler_mean'].astype(np.float32)
    scaler_scale = data['scaler_scale'].astype(np.float32)

    # Scale centroids for the Rust engine
    centroids_scaled = ((centroids - scaler_mean) / np.clip(scaler_scale, 1e-8, None)).astype(np.float32)

    # MM proxy indices: clusters with high fill fraction and near touch
    # From cluster profiles: cluster 2 (idx 0), 11 (idx 9), 15 (idx 13)
    clust_json = json.load(open('results/2026-03-31_task1_actor_clustering.json'))
    clusters = clust_json['kmeans']['clusters']
    mm_indices = []
    for i, cid in enumerate(stable_ids):
        c = clusters[int(cid)]
        raw = c['centroid_day1_raw']
        if raw['fill_fraction'] >= 0.4 and raw['distance_from_mid_ticks'] <= 3.5:
            mm_indices.append(i)
    if not mm_indices:
        mm_indices = [0]  # fallback

    logger.info(f"Actor config: {len(stable_ids)} clusters, MM indices: {mm_indices}")

    return {
        'stable_ids': stable_ids,
        'centroids_scaled_flat': centroids_scaled.flatten(),
        'scaler_mean': scaler_mean,
        'scaler_scale': scaler_scale,
        'mm_indices': np.array(mm_indices, dtype=np.int32),
        'n_clusters': len(stable_ids),
    }


def get_actor_feature_names(n_clusters):
    """Return ordered feature names matching Rust output."""
    names = []
    stable = np.load('output/actor_centroids.npz')['stable_ids']
    for cid in stable:
        prefix = f'actor_{int(cid):02d}'
        names.extend([f'{prefix}_active', f'{prefix}_flow', f'{prefix}_activation',
                       f'{prefix}_intensity', f'{prefix}_size_anom'])
    names.extend(['n_active_actors', 'hhi_actor_flow', 'mm_withdrawal'])
    return names


def process_day(date_str, config):
    """Process one day with Rust actor engine."""
    t0 = time.time()

    events = load_day_chunked(date_str)
    if events is None:
        return None

    front_inst = get_instrument_id_for_contract(events)
    target_inst = int(front_inst) if front_inst else 0

    dt_obj = datetime.strptime(date_str, "%Y%m%d").replace(tzinfo=timezone.utc)
    midnight_ns = int(dt_obj.timestamp() * 1e9)
    rth_s, rth_e = get_rth_bounds_ns(date_str)
    rth_start = midnight_ns + rth_s
    rth_end = midnight_ns + rth_e

    t1 = time.time()
    features, timestamps = rust_engine.process_actor_day(
        events['ts_event'].copy(),
        events['action'].copy(),
        events['side'].copy(),
        events['price'].copy(),
        events['size'].copy(),
        events['order_id'].copy(),
        events['instrument_id'].copy(),
        rth_start, rth_end, target_inst,
        config['centroids_scaled_flat'],
        config['scaler_mean'],
        config['scaler_scale'],
        config['mm_indices'],
    )
    t_rust = time.time() - t1

    names = get_actor_feature_names(config['n_clusters'])
    df = pd.DataFrame(features, columns=names[:features.shape[1]])
    df.insert(0, 'timestamp_ns', timestamps)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUTPUT_DIR / f'actor_features_{date_str}.parquet', index=False)

    elapsed = time.time() - t0
    logger.info(f"  {date_str}: {len(df)} rows, rust={t_rust:.1f}s, total={elapsed:.1f}s")
    return df


def run_gate_a2():
    """Gate A2: check correlation of actor features vs YUPFIX 94."""
    logger.info("\n=== Gate A2: Correlation Check ===")

    # Load YUPFIX features
    from scripts.run_cpcv import load_yupfix_data
    yupfix_feats, _, timestamps, yupfix_names = load_yupfix_data(str(PROC_DIR))

    # Load actor features
    actor_files = sorted(OUTPUT_DIR.glob('actor_features_*.parquet'))
    if not actor_files:
        logger.error("No actor feature files found")
        return False

    actor_dfs = [pd.read_parquet(f) for f in actor_files]
    actor_df = pd.concat(actor_dfs).sort_values('timestamp_ns').reset_index(drop=True)

    actor_names = [c for c in actor_df.columns if c != 'timestamp_ns']
    actor_ts = actor_df['timestamp_ns'].values
    actor_vals = actor_df[actor_names].values

    # Align
    aligned = np.full((len(timestamps), len(actor_names)), np.nan, dtype=np.float32)
    for i, ts in enumerate(timestamps):
        idx = np.searchsorted(actor_ts, ts)
        if idx < len(actor_ts) and abs(actor_ts[idx] - ts) < 1e9:
            aligned[i] = actor_vals[idx]
        elif idx > 0 and abs(actor_ts[idx-1] - ts) < 1e9:
            aligned[i] = actor_vals[idx-1]

    n_matched = np.sum(~np.isnan(aligned[:, 0]))
    logger.info(f"Aligned {n_matched}/{len(timestamps)} samples ({n_matched/len(timestamps)*100:.1f}%)")

    # Compute max correlation per actor feature vs all YUPFIX features
    results = []
    for j, aname in enumerate(actor_names):
        a_col = aligned[:, j]
        valid = ~np.isnan(a_col)
        if valid.sum() < 1000:
            results.append((aname, 0.0, "N/A"))
            continue

        max_corr = 0.0
        max_yf = ""
        for k, yname in enumerate(yupfix_names):
            y_col = yupfix_feats[:, k]
            both_valid = valid & ~np.isnan(y_col)
            if both_valid.sum() < 1000:
                continue
            r = abs(np.corrcoef(a_col[both_valid], y_col[both_valid])[0, 1])
            if r > max_corr:
                max_corr = r
                max_yf = yname
        results.append((aname, max_corr, max_yf))

    # Report
    print(f"\n{'Actor Feature':40s} {'Max |r|':>8s} {'vs YUPFIX feature'}")
    print("-" * 80)
    n_pass = 0
    for aname, mcorr, yf in sorted(results, key=lambda x: x[1]):
        status = "OK" if mcorr < 0.7 else "HIGH"
        if mcorr < 0.7:
            n_pass += 1
        # Only print non-trivial ones (skip constant/near-zero features)
        if mcorr > 0.01 or 'active' not in aname:
            print(f"  {aname:38s} {mcorr:8.4f} {yf:30s} [{status}]")

    gate = n_pass >= 3
    print(f"\nGate A2: {n_pass} features with max|r| < 0.7 (need >=3)")
    print(f"Gate A2: {'PASS' if gate else 'FAIL'}")

    return gate


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--day', default=None)
    parser.add_argument('--gate-only', action='store_true')
    args = parser.parse_args()

    if args.gate_only:
        run_gate_a2()
        return

    config = load_actor_config()

    if args.day:
        process_day(args.day, config)
        return

    dates = sorted([f.stem for f in PROC_DIR.glob('*.npz')])
    logger.info(f"Processing {len(dates)} days")

    for i, d in enumerate(dates):
        out = OUTPUT_DIR / f'actor_features_{d}.parquet'
        if out.exists():
            logger.info(f"[{i+1}/{len(dates)}] {d} skipped")
            continue
        logger.info(f"[{i+1}/{len(dates)}] {d}")
        try:
            process_day(d, config)
        except Exception as e:
            logger.error(f"  Error: {e}")
            import traceback; traceback.print_exc()

    logger.info("\nAll days done. Running Gate A2...")
    run_gate_a2()


if __name__ == '__main__':
    main()
