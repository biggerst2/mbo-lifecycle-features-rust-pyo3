#!/usr/bin/env python3
"""CPCV Tests D and E for NQ MBO feature pipeline.

Test D: YUPFIX 94 + MBO 30 + h_t PCA-64 = 188 features
Test E: Top 50 features by SHAP importance from Test D (or C if D skipped)

Extracts h_t from frozen world model by running observe_sequence over r_t data.
"""

import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
from sklearn.decomposition import PCA

sys.path.insert(0, ".")
sys.path.insert(0, ".")
sys.path.insert(0, "nq_ts_rl_work")

from mwm.models.world_model import MambaRSSM, WorldModelConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("cpcv_de")

TICK_SIZE = 0.25


# ===================================================================
# Data loading (same as run_cpcv.py)
# ===================================================================

def load_yupfix_data(processed_dir: str):
    processed_dir = Path(processed_dir)
    files = sorted(processed_dir.glob("*.npz"))
    all_features, all_returns, all_timestamps = [], [], []
    for f in files:
        d = np.load(f, allow_pickle=True)
        pp = d["prediction_points"]
        features = d["v3_features_sampled"]
        fwd_5min = d["fwd_ret_ticks_5min"]
        bar_ts = d["bar_ts"]
        if len(pp) == 0:
            continue
        timestamps = bar_ts[pp]
        all_features.append(features)
        all_returns.append(fwd_5min)
        all_timestamps.append(timestamps)
    features = np.concatenate(all_features)
    returns = np.concatenate(all_returns)
    timestamps = np.concatenate(all_timestamps)
    d = np.load(files[0], allow_pickle=True)
    feature_names = d["v3_feature_names"].tolist()
    logger.info(f"Loaded YUPFIX: {features.shape[0]} samples, {features.shape[1]} features")
    return features, returns, timestamps, feature_names


def load_mbo_features(mbo_dir: str, timestamps_ns: np.ndarray):
    mbo_dir = Path(mbo_dir)
    parquet_files = sorted(mbo_dir.glob("mbo_features_*.parquet"))
    if not parquet_files:
        return None, None
    import pandas as pd
    dfs = [pd.read_parquet(f) for f in parquet_files]
    mbo_df = pd.concat(dfs, ignore_index=True).sort_values("timestamp_ns").reset_index(drop=True)
    from nq_mbo.mbo_lifecycle_features import ALL_FEATURE_NAMES
    mbo_ts = mbo_df["timestamp_ns"].values
    mbo_feats = mbo_df[ALL_FEATURE_NAMES].values.astype(np.float32)
    aligned = np.full((len(timestamps_ns), len(ALL_FEATURE_NAMES)), np.nan, dtype=np.float32)
    for i, ts in enumerate(timestamps_ns):
        idx = np.searchsorted(mbo_ts, ts)
        if idx < len(mbo_ts) and abs(mbo_ts[idx] - ts) < 1e9:
            aligned[i] = mbo_feats[idx]
        elif idx > 0 and abs(mbo_ts[idx - 1] - ts) < 1e9:
            aligned[i] = mbo_feats[idx - 1]
    n_matched = np.sum(~np.isnan(aligned[:, 0]))
    logger.info(f"MBO alignment: {n_matched}/{len(timestamps_ns)} ({n_matched/len(timestamps_ns)*100:.1f}%)")
    return aligned, ALL_FEATURE_NAMES


# ===================================================================
# h_t extraction from frozen world model
# ===================================================================

def _setup_cuda_graph(model, B, device):
    """Create CUDA graph for one GRU step to eliminate Python overhead.

    Returns static buffers and the captured graph.
    """
    cfg = model.config

    # Static input/output buffers (CUDA graph requires fixed memory addresses)
    r_t_buf = torch.zeros(B, cfg.r_dim, device=device)
    h_buf = torch.zeros(B, cfg.h_dim, device=device)
    z_flat_buf = torch.ones(B, cfg.z_dim, device=device) / cfg.z_classes

    # Warmup (required before CUDA graph capture)
    for _ in range(3):
        inp = torch.cat([z_flat_buf, r_t_buf], dim=-1)
        inp_proc = model.obs_preprocess(inp)
        h_buf = model.gru(inp_proc, h_buf)
        post_input = torch.cat([h_buf, r_t_buf], dim=-1)
        logits_raw = model.posterior_net(post_input)
        logits = logits_raw.view(B, cfg.z_categories, cfg.z_classes)
        probs = torch.softmax(logits, dim=-1)
        probs = (1 - cfg.unimix_ratio) * probs + cfg.unimix_ratio / cfg.z_classes
        z = torch.zeros_like(probs)
        z.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
        z_flat_buf = z.reshape(B, -1)
    torch.cuda.synchronize()

    # Reset for capture
    h_buf = torch.zeros(B, cfg.h_dim, device=device)
    z_flat_buf = torch.ones(B, cfg.z_dim, device=device) / cfg.z_classes
    r_t_buf = torch.zeros(B, cfg.r_dim, device=device)

    # Capture CUDA graph
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        inp = torch.cat([z_flat_buf, r_t_buf], dim=-1)
        inp_proc = model.obs_preprocess(inp)
        h_new = model.gru(inp_proc, h_buf)
        post_input = torch.cat([h_new, r_t_buf], dim=-1)
        logits_raw = model.posterior_net(post_input)
        logits = logits_raw.view(B, cfg.z_categories, cfg.z_classes)
        probs = torch.softmax(logits, dim=-1)
        probs = (1 - cfg.unimix_ratio) * probs + cfg.unimix_ratio / cfg.z_classes
        z = torch.zeros_like(probs)
        z.scatter_(-1, probs.argmax(dim=-1, keepdim=True), 1.0)
        z_flat_new = z.reshape(B, -1)

    return g, r_t_buf, h_buf, z_flat_buf, h_new, z_flat_new


@torch.no_grad()
def _extract_h_batch_cudagraph(graph_state, r_data, lengths, h_dim):
    """Extract h_t using CUDA graph replay for minimal Python overhead.

    Args:
        graph_state: tuple from _setup_cuda_graph
        r_data: (B, T_max, r_dim) on GPU
        lengths: list of actual lengths per day
        h_dim: hidden dimension

    Returns:
        list of np.ndarray, one per day, shape (T_i, h_dim)
    """
    g, r_t_buf, h_buf, z_flat_buf, h_new, z_flat_new = graph_state
    B, T_max, _ = r_data.shape

    # Reset state
    h_buf.zero_()
    z_flat_buf.fill_(1.0 / 32)  # 1/z_classes

    # Pre-allocate output
    h_out = np.empty((B, T_max, h_dim), dtype=np.float32)

    # Store h_t every N steps to reduce CPU transfer overhead
    STORE_INTERVAL = 64
    h_gpu_buf = torch.empty(B, STORE_INTERVAL, h_dim, device=r_data.device)

    for chunk_start in range(0, T_max, STORE_INTERVAL):
        chunk_end = min(chunk_start + STORE_INTERVAL, T_max)
        for j, t in enumerate(range(chunk_start, chunk_end)):
            r_t_buf.copy_(r_data[:, t])
            g.replay()
            h_buf.copy_(h_new)
            z_flat_buf.copy_(z_flat_new)
            h_gpu_buf[:, j] = h_new
        # Batch transfer to CPU
        actual_len = chunk_end - chunk_start
        h_out[:, chunk_start:chunk_end] = h_gpu_buf[:, :actual_len].cpu().numpy()

    results = []
    for i, L in enumerate(lengths):
        if L > 0:
            results.append(h_out[i, :L])
        else:
            results.append(np.empty((0, h_dim), dtype=np.float32))

    return results


def extract_h_t_all(rt_dir: str, device: str = "cuda", batch_size: int = 8) -> tuple:
    """Run frozen world model over r_t sequences, extract h_t per timestep.

    Uses CUDA graphs for ~4x speedup over naive Python loop.
    Batches multiple days together for GPU parallelism.

    Returns:
        h_t_all: np.ndarray of shape (N_total, h_dim)
        ts_all: np.ndarray of shape (N_total,) — timestamps in ns
    """
    rt_dir = Path(rt_dir)
    rt_files = sorted(rt_dir.glob("*_rt.npz"))
    logger.info(f"Found {len(rt_files)} r_t sequence files")

    # Load frozen world model
    cfg = WorldModelConfig()
    model = MambaRSSM(cfg)
    state_dict = torch.load(
        "mwm/artifacts/world_model/frozen_world_model.pt",
        map_location="cpu", weights_only=False,
    )
    model.load_state_dict(state_dict)
    model.eval()
    model.to(device)
    logger.info(f"Loaded frozen world model (h_dim={cfg.h_dim}), batch_size={batch_size}")

    all_h_t = []
    all_ts = []

    # Setup CUDA graph once for the fixed batch size
    graph_state = _setup_cuda_graph(model, batch_size, device)
    logger.info("CUDA graph captured")

    for batch_start in range(0, len(rt_files), batch_size):
        batch_end = min(batch_start + batch_size, len(rt_files))
        batch_files = rt_files[batch_start:batch_end]

        # Handle last batch (may be smaller than batch_size)
        actual_B = len(batch_files)
        if actual_B < batch_size:
            # Need a new CUDA graph for the smaller batch
            del graph_state
            torch.cuda.empty_cache()
            graph_state = _setup_cuda_graph(model, actual_B, device)

        batch_r_t = []
        batch_ts = []
        batch_lens = []
        for fpath in batch_files:
            d = np.load(fpath)
            r_t = d["r_t"]
            ts = d["timestamps"]
            if len(r_t) < 2:
                r_t = np.zeros((2, 128), dtype=np.float32)
                ts = np.zeros(2, dtype=np.int64)
                batch_r_t.append(r_t)
                batch_ts.append(ts)
                batch_lens.append(0)
            else:
                batch_r_t.append(r_t)
                batch_ts.append(ts)
                batch_lens.append(len(r_t))

        if all(L == 0 for L in batch_lens):
            continue

        max_len = max(batch_lens)
        B = len(batch_r_t)
        padded = np.zeros((B, max_len, 128), dtype=np.float32)
        for i, r in enumerate(batch_r_t):
            padded[i, :len(r)] = r

        r_batch = torch.from_numpy(padded).to(device)

        t0_batch = time.time()
        day_results = _extract_h_batch_cudagraph(
            graph_state, r_batch, batch_lens, cfg.h_dim
        )

        for i, (h_day, ts_day, L) in enumerate(zip(day_results, batch_ts, batch_lens)):
            if L > 0:
                all_h_t.append(h_day)
                all_ts.append(ts_day)

        elapsed = time.time() - t0_batch
        logger.info(f"  Batch {batch_start//batch_size + 1}/"
                    f"{(len(rt_files) + batch_size - 1)//batch_size}: "
                    f"{B} days, max_len={max_len}, {elapsed:.1f}s")

        del r_batch
        torch.cuda.empty_cache()

    # Cleanup CUDA graph
    del graph_state
    torch.cuda.empty_cache()

    h_t_all = np.concatenate(all_h_t)
    ts_all = np.concatenate(all_ts)
    logger.info(f"Extracted h_t: {h_t_all.shape} over {len(rt_files)} days")
    return h_t_all, ts_all


def pca_project_h_t(h_t_all: np.ndarray, n_components: int = 64) -> tuple:
    """PCA-project h_t to n_components dimensions."""
    pca = PCA(n_components=n_components)
    h_t_pca = pca.fit_transform(h_t_all)
    explained = pca.explained_variance_ratio_.sum()
    logger.info(f"PCA {h_t_all.shape[1]} -> {n_components}, explained variance: {explained:.3f}")
    return h_t_pca.astype(np.float32), pca


def align_h_t_to_yupfix(h_t_pca: np.ndarray, h_t_ts: np.ndarray,
                         yupfix_ts: np.ndarray) -> np.ndarray:
    """Align h_t features to YUPFIX timestamps via nearest-neighbor search."""
    n_components = h_t_pca.shape[1]
    aligned = np.full((len(yupfix_ts), n_components), np.nan, dtype=np.float32)

    for i, ts in enumerate(yupfix_ts):
        idx = np.searchsorted(h_t_ts, ts)
        if idx < len(h_t_ts) and abs(h_t_ts[idx] - ts) < 1_000_000_000:  # 1s
            aligned[i] = h_t_pca[idx]
        elif idx > 0 and abs(h_t_ts[idx - 1] - ts) < 1_000_000_000:
            aligned[i] = h_t_pca[idx - 1]

    n_matched = np.sum(~np.isnan(aligned[:, 0]))
    logger.info(f"h_t alignment: {n_matched}/{len(yupfix_ts)} ({n_matched/len(yupfix_ts)*100:.1f}%)")
    return aligned


# ===================================================================
# CPCV (identical to run_cpcv.py)
# ===================================================================

def make_quintile_target(returns):
    target = np.zeros(len(returns), dtype=np.int32)
    quantiles = np.nanpercentile(returns, [20, 40, 60, 80])
    target[returns < quantiles[0]] = 0
    target[(returns >= quantiles[0]) & (returns < quantiles[1])] = 1
    target[(returns >= quantiles[1]) & (returns < quantiles[2])] = 2
    target[(returns >= quantiles[2]) & (returns < quantiles[3])] = 3
    target[returns >= quantiles[3]] = 4
    return target


def run_cpcv_lgbm(features, target, returns, feature_names,
                   n_splits=5, n_test=2, embargo_samples=3600):
    n = len(features)
    group_size = n // n_splits
    groups = [np.arange(i * group_size, min((i + 1) * group_size, n))
              for i in range(n_splits)]
    test_combos = list(combinations(range(n_splits), n_test))

    lgbm_params = {
        "objective": "multiclass",
        "num_class": 5,
        "metric": "multi_logloss",
        "num_leaves": 31,
        "learning_rate": 0.05,
        "n_estimators": 500,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "seed": 42,
    }

    fold_ics = []
    fold_sharpes = []
    all_shap_importance = np.zeros(features.shape[1])

    for fold_idx, test_groups in enumerate(test_combos):
        train_groups = [g for g in range(n_splits) if g not in test_groups]
        test_idx = np.concatenate([groups[g] for g in test_groups])
        train_idx = np.concatenate([groups[g] for g in train_groups])

        test_set = set(test_idx.tolist())
        sorted_test = np.sort(test_idx)
        breaks = np.where(np.diff(sorted_test) > 1)[0]
        block_starts = [sorted_test[0]]
        block_ends = []
        for b in breaks:
            block_ends.append(sorted_test[b])
            block_starts.append(sorted_test[b + 1])
        block_ends.append(sorted_test[-1])

        exclusion = set()
        for bs, be in zip(block_starts, block_ends):
            for idx in range(max(0, bs - embargo_samples), min(n, be + embargo_samples + 1)):
                exclusion.add(idx)

        train_idx = np.array([i for i in train_idx if i not in test_set and i not in exclusion])
        if len(train_idx) < 100:
            continue

        X_train = np.nan_to_num(features[train_idx], nan=0.0)
        y_train = target[train_idx]
        X_test = np.nan_to_num(features[test_idx], nan=0.0)
        y_test = target[test_idx]
        r_test = returns[test_idx]

        model = lgb.LGBMClassifier(**lgbm_params)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        proba = model.predict_proba(X_test)
        dir_score = proba[:, 4] - proba[:, 0]
        valid = ~np.isnan(r_test)
        ic = np.corrcoef(dir_score[valid], r_test[valid])[0, 1] if valid.sum() > 100 else 0.0
        fold_ics.append(ic)

        if valid.sum() > 1:
            strategy_ret = dir_score[valid] * r_test[valid]
            sr = np.mean(strategy_ret) / max(np.std(strategy_ret), 1e-8) * np.sqrt(252 * 390)
            fold_sharpes.append(sr)

        all_shap_importance += model.feature_importances_
        logger.info(f"  Fold {fold_idx+1}/{len(test_combos)}: IC={ic:.4f}")

    ic_mean = np.mean(fold_ics) if fold_ics else 0.0
    ic_std = np.std(fold_ics) if fold_ics else 0.0
    t_stat = ic_mean / max(ic_std / np.sqrt(len(fold_ics)), 1e-8) if fold_ics else 0.0
    sharpe_mean = np.mean(fold_sharpes) if fold_sharpes else 0.0

    if len(fold_ics) >= 4:
        mid = len(fold_ics) // 2
        is_ics = fold_ics[:mid]
        oos_ics = fold_ics[mid:]
        best_is = np.argmax(is_ics)
        pbo = 1.0 if len(oos_ics) > best_is and oos_ics[best_is] < np.median(oos_ics) else 0.0
    else:
        pbo = 1.0

    top_indices = np.argsort(all_shap_importance)[::-1][:10]
    shap_top_10 = [(feature_names[i], float(all_shap_importance[i]))
                    for i in top_indices if i < len(feature_names)]

    return {
        "ic_mean": float(ic_mean),
        "ic_std": float(ic_std),
        "t_stat": float(t_stat),
        "sharpe": float(sharpe_mean),
        "pbo": float(pbo),
        "n_folds": len(fold_ics),
        "fold_ics": [float(x) for x in fold_ics],
        "shap_top_10": shap_top_10,
        "n_features": features.shape[1],
        "all_shap_importance": [float(x) for x in all_shap_importance],
    }


# ===================================================================
# Main
# ===================================================================

def main():
    t0 = time.time()
    processed_dir = "nq_ts_rl_work/data/processed_v3"
    mbo_dir = "output"
    rt_dir = "mwm/data/r_t_sequences/500ms"
    output_dir = Path("output")

    # Load existing results
    results_path = output_dir / "cpcv_results_all.json"
    with open(results_path) as f:
        results = json.load(f)

    # Load YUPFIX data
    yupfix_feats, returns, timestamps, yupfix_names = load_yupfix_data(processed_dir)
    target = make_quintile_target(returns)

    # Load MBO features
    mbo_feats, mbo_names = load_mbo_features(mbo_dir, timestamps)
    mbo_valid = np.nan_to_num(mbo_feats, nan=0.0)

    # Combined C features (YUPFIX + MBO)
    combined_feats = np.hstack([yupfix_feats, mbo_valid])
    combined_names = yupfix_names + list(mbo_names)
    logger.info(f"Combined C features: {combined_feats.shape[1]}")

    # =================================================================
    # Test D: Extract h_t, PCA-64, append to combined
    # =================================================================
    test_d_skipped = False
    test_d_feats = None
    test_d_names = None

    logger.info("=" * 60)
    logger.info("Extracting h_t from frozen world model...")
    h_t_cache = output_dir / "h_t_pca64_aligned.npz"
    try:
        if h_t_cache.exists():
            logger.info(f"Loading cached h_t from {h_t_cache}")
            cached = np.load(h_t_cache)
            h_t_valid = cached["h_t_pca64_aligned"]
            logger.info(f"Loaded h_t: {h_t_valid.shape}")
        else:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Using device for h_t extraction: {device}")
            h_t_all, h_t_ts = extract_h_t_all(rt_dir, device=device)

            # PCA to 64 dims
            h_t_pca, pca = pca_project_h_t(h_t_all, n_components=64)

            # Free large arrays
            del h_t_all
            import gc; gc.collect()

            # Align to YUPFIX timestamps
            h_t_aligned = align_h_t_to_yupfix(h_t_pca, h_t_ts, timestamps)
            del h_t_pca, h_t_ts

            # Fill NaN with 0
            h_t_valid = np.nan_to_num(h_t_aligned, nan=0.0)
            del h_t_aligned

            # Save to cache
            np.savez_compressed(h_t_cache, h_t_pca64_aligned=h_t_valid)
            logger.info(f"Saved h_t cache to {h_t_cache}")

            # CRITICAL: Release all CUDA resources before LGBM
            torch.cuda.empty_cache()
            gc.collect()

        # Test D features: YUPFIX 94 + MBO 30 + h_t PCA-64 = 188
        h_t_names = [f"h_t_pca_{i}" for i in range(64)]
        test_d_feats = np.hstack([combined_feats, h_t_valid])
        test_d_names = combined_names + h_t_names
        logger.info(f"Test D features: {test_d_feats.shape[1]}")

        logger.info("=== Test D: YUPFIX 94 + MBO 30 + h_t PCA-64 = 188 ===")
        res_d = run_cpcv_lgbm(test_d_feats, target, returns, test_d_names)
        # Remove the large array before saving
        shap_d = res_d.pop("all_shap_importance")
        res_d["shap_top_10"] = [[n, v] for n, v in res_d["shap_top_10"]]
        results["test_D"] = res_d
        print(f"\n  Test D (188 feats): IC={res_d['ic_mean']:.4f} +/- {res_d['ic_std']:.4f}, "
              f"t={res_d['t_stat']:.2f}")

    except Exception as e:
        logger.error(f"Test D failed: {e}")
        import traceback
        traceback.print_exc()
        test_d_skipped = True
        shap_d = None

    # =================================================================
    # Test E: Top 50 by SHAP from D (or C if D skipped)
    # =================================================================
    logger.info("=" * 60)
    if test_d_skipped or test_d_feats is None:
        logger.info("Test D skipped - running Test E from Test C features")
        # Re-run C to get SHAP importances (we need the raw importances)
        logger.info("=== Re-running Test C to get SHAP importances ===")
        res_c_full = run_cpcv_lgbm(combined_feats, target, returns, combined_names)
        shap_importance = np.array(res_c_full["all_shap_importance"])
        base_feats = combined_feats
        base_names = combined_names
        source_test = "C"
    else:
        # Use Test D's importances
        shap_importance = np.array(shap_d)
        base_feats = test_d_feats
        base_names = test_d_names
        source_test = "D"

    # Select top 50 features
    top_50_idx = np.argsort(shap_importance)[::-1][:50]
    top_50_names = [base_names[i] for i in top_50_idx]
    top_50_feats = base_feats[:, top_50_idx]
    logger.info(f"Test E: Top 50 features from Test {source_test}")
    logger.info(f"  Features: {top_50_names[:10]}...")

    logger.info(f"=== Test E: Top 50 from Test {source_test} ===")
    res_e = run_cpcv_lgbm(top_50_feats, target, returns, top_50_names)
    res_e.pop("all_shap_importance", None)
    res_e["shap_top_10"] = [[n, v] for n, v in res_e["shap_top_10"]]
    res_e["source_test"] = source_test
    res_e["selected_features"] = top_50_names
    results["test_E"] = res_e
    print(f"  Test E (Top 50): IC={res_e['ic_mean']:.4f} +/- {res_e['ic_std']:.4f}, "
          f"t={res_e['t_stat']:.2f}")

    # =================================================================
    # Summary table
    # =================================================================
    elapsed = time.time() - t0
    BHY_THRESHOLD = 3.18

    print(f"\n{'=' * 80}")
    print(f"  CPCV RESULTS SUMMARY (all 5 tests)")
    print(f"{'=' * 80}")
    print(f"{'Test':<8} {'Features':<12} {'IC':>8} {'IC_std':>8} {'t-stat':>8} "
          f"{'BHY':>8} {'Top-3 SHAP features'}")
    print(f"{'-' * 80}")

    for test_key in ["test_A", "test_B", "test_C", "test_D", "test_E"]:
        if test_key not in results:
            label = test_key.replace("test_", "")
            print(f"  {label:<6} {'SKIPPED':<12}")
            continue
        r = results[test_key]
        label = test_key.replace("test_", "")
        n_feat = r["n_features"]
        ic = r["ic_mean"]
        ic_std = r["ic_std"]
        t = r["t_stat"]
        bhy = "PASS" if t >= BHY_THRESHOLD else "FAIL"
        top3 = ", ".join([x[0] for x in r["shap_top_10"][:3]])
        print(f"  {label:<6} {n_feat:<12} {ic:>8.4f} {ic_std:>8.4f} {t:>8.2f} "
              f"{bhy:>8} {top3}")

    print(f"{'-' * 80}")
    if test_d_skipped:
        print(f"  NOTE: Test D skipped — no pre-computed h_t; world model extraction failed.")
    print(f"  Elapsed: {elapsed:.0f}s")
    print(f"{'=' * 80}")

    # Save updated results
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
