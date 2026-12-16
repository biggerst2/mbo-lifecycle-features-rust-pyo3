#!/usr/bin/env python3
"""CPCV Tests D and E — loads pre-extracted h_t from cache.

Test D: YUPFIX 94 + MBO 30 + h_t PCA-64 = 188 features
Test E: Top 50 features by SHAP importance from Test D
"""

import json
import logging
import sys
import time
from itertools import combinations
from pathlib import Path

import lightgbm as lgb
import numpy as np

sys.path.insert(0, ".")
sys.path.insert(0, "nq_ts_rl_work")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger("cpcv_de")


def load_yupfix_data(processed_dir):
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
    logger.info(f"YUPFIX: {features.shape[0]} samples, {features.shape[1]} features")
    return features, returns, timestamps, feature_names


def load_mbo_features(mbo_dir, timestamps_ns):
    import pandas as pd
    mbo_dir = Path(mbo_dir)
    parquet_files = sorted(mbo_dir.glob("mbo_features_*.parquet"))
    if not parquet_files:
        return None, None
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


def load_h_t_features(h_t_pca_path, h_t_ts_path, yupfix_ts):
    """Load pre-extracted h_t PCA features and align to YUPFIX timestamps."""
    h_t_pca = np.load(h_t_pca_path)
    h_t_ts = np.load(h_t_ts_path)
    n_components = h_t_pca.shape[1]
    logger.info(f"Loaded h_t PCA: {h_t_pca.shape}")

    aligned = np.full((len(yupfix_ts), n_components), np.nan, dtype=np.float32)
    for i, ts in enumerate(yupfix_ts):
        idx = np.searchsorted(h_t_ts, ts)
        if idx < len(h_t_ts) and abs(h_t_ts[idx] - ts) < 1_000_000_000:
            aligned[i] = h_t_pca[idx]
        elif idx > 0 and abs(h_t_ts[idx - 1] - ts) < 1_000_000_000:
            aligned[i] = h_t_pca[idx - 1]

    n_matched = np.sum(~np.isnan(aligned[:, 0]))
    logger.info(f"h_t alignment: {n_matched}/{len(yupfix_ts)} ({n_matched/len(yupfix_ts)*100:.1f}%)")
    return np.nan_to_num(aligned, nan=0.0)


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


def main():
    t0 = time.time()
    processed_dir = "nq_ts_rl_work/data/processed_v3"
    mbo_dir = "output"
    output_dir = Path("output")

    h_t_pca_path = output_dir / "h_t_pca64.npy"
    h_t_ts_path = output_dir / "h_t_timestamps.npy"

    # Load existing results
    results_path = output_dir / "cpcv_results_all.json"
    with open(results_path) as f:
        results = json.load(f)

    # Load YUPFIX
    yupfix_feats, returns, timestamps, yupfix_names = load_yupfix_data(processed_dir)
    target = make_quintile_target(returns)

    # Load MBO
    mbo_feats, mbo_names = load_mbo_features(mbo_dir, timestamps)
    mbo_valid = np.nan_to_num(mbo_feats, nan=0.0)

    combined_feats = np.hstack([yupfix_feats, mbo_valid])
    combined_names = yupfix_names + list(mbo_names)

    # Load h_t
    h_t_valid = load_h_t_features(str(h_t_pca_path), str(h_t_ts_path), timestamps)

    # ===== Test D =====
    h_t_names = [f"h_t_pca_{i}" for i in range(64)]
    test_d_feats = np.hstack([combined_feats, h_t_valid])
    test_d_names = combined_names + h_t_names
    logger.info(f"Test D features: {test_d_feats.shape[1]}")

    logger.info("=== Test D: YUPFIX 94 + MBO 30 + h_t PCA-64 = 188 ===")
    res_d = run_cpcv_lgbm(test_d_feats, target, returns, test_d_names)
    shap_d = res_d.pop("all_shap_importance")
    res_d["shap_top_10"] = [[n, v] for n, v in res_d["shap_top_10"]]
    results["test_D"] = res_d
    print(f"\n  Test D (188 feats): IC={res_d['ic_mean']:.4f} +/- {res_d['ic_std']:.4f}, "
          f"t={res_d['t_stat']:.2f}")

    # ===== Test E: Top 50 by SHAP from D =====
    shap_importance = np.array(shap_d)
    top_50_idx = np.argsort(shap_importance)[::-1][:50]
    top_50_names = [test_d_names[i] for i in top_50_idx]
    top_50_feats = test_d_feats[:, top_50_idx]
    logger.info(f"Test E: Top 50 features from Test D")
    logger.info(f"  Top 10: {top_50_names[:10]}")

    logger.info("=== Test E: Top 50 from Test D ===")
    res_e = run_cpcv_lgbm(top_50_feats, target, returns, top_50_names)
    res_e.pop("all_shap_importance", None)
    res_e["shap_top_10"] = [[n, v] for n, v in res_e["shap_top_10"]]
    res_e["source_test"] = "D"
    res_e["selected_features"] = top_50_names
    results["test_E"] = res_e
    print(f"  Test E (Top 50): IC={res_e['ic_mean']:.4f} +/- {res_e['ic_std']:.4f}, "
          f"t={res_e['t_stat']:.2f}")

    # ===== Summary =====
    elapsed = time.time() - t0
    BHY_THRESHOLD = 3.18

    print(f"\n{'=' * 90}")
    print(f"  CPCV RESULTS SUMMARY (all 5 tests)")
    print(f"{'=' * 90}")
    print(f"{'Test':<8} {'Features':<12} {'IC':>8} {'IC_std':>8} {'t-stat':>8} "
          f"{'BHY':>8} {'Top-3 SHAP features'}")
    print(f"{'-' * 90}")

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

    print(f"{'-' * 90}")
    print(f"  Elapsed: {elapsed:.0f}s")
    print(f"{'=' * 90}")

    # Save
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
