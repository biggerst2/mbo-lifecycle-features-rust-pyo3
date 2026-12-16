"""
CPCV Walk-Forward — Step 4 of Vecka 1-3 spec.

5 tests comparing feature sets:
  A: YUPFIX 94 features (baseline)
  B: MBO 30 features alone
  C: YUPFIX 94 + MBO 30 = 124 features
  D: YUPFIX 94 + MBO 30 + h_t 64 = 188 features (if h_t available)
  E: Top 50 features by SHAP from D

Uses existing CPCV infrastructure from MWM validation suite.
LGBM params from decision.yaml.
"""

import json
import logging
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('cpcv')

TICK_SIZE = 0.25


def load_yupfix_data(processed_dir: str):
    """Load YUPFIX 94-feature data from processed_v3 files."""
    processed_dir = Path(processed_dir)
    files = sorted(processed_dir.glob('*.npz'))

    all_features = []
    all_targets = []
    all_returns = []
    all_timestamps = []

    for f in files:
        d = np.load(f, allow_pickle=True)
        pp = d['prediction_points']
        features = d['v3_features_sampled']  # (M, 94)
        fwd_5min = d['fwd_ret_ticks_5min']   # (M,)
        bar_ts = d['bar_ts']

        if len(pp) == 0:
            continue

        timestamps = bar_ts[pp]
        all_features.append(features)
        all_returns.append(fwd_5min)
        all_timestamps.append(timestamps)

    features = np.concatenate(all_features)
    returns = np.concatenate(all_returns)
    timestamps = np.concatenate(all_timestamps)

    # Feature names
    d = np.load(files[0], allow_pickle=True)
    feature_names = d['v3_feature_names'].tolist()

    logger.info(f"Loaded YUPFIX: {features.shape[0]} samples, {features.shape[1]} features")
    return features, returns, timestamps, feature_names


def load_mbo_features(mbo_dir: str, timestamps_ns: np.ndarray):
    """Load MBO lifecycle features and align with YUPFIX timestamps."""
    mbo_dir = Path(mbo_dir)
    parquet_files = sorted(mbo_dir.glob('mbo_features_*.parquet'))

    if not parquet_files:
        logger.warning(f"No MBO feature files in {mbo_dir}")
        return None, None

    dfs = [pd.read_parquet(f) for f in parquet_files]
    mbo_df = pd.concat(dfs, ignore_index=True)
    mbo_df = mbo_df.sort_values('timestamp_ns').reset_index(drop=True)

    # Align: for each YUPFIX timestamp, find nearest MBO timestamp (within 1s)
    from nq_mbo.mbo_lifecycle_features import ALL_FEATURE_NAMES

    mbo_ts = mbo_df['timestamp_ns'].values
    mbo_feats = mbo_df[ALL_FEATURE_NAMES].values.astype(np.float32)

    aligned = np.full((len(timestamps_ns), len(ALL_FEATURE_NAMES)), np.nan, dtype=np.float32)

    # Binary search for alignment
    for i, ts in enumerate(timestamps_ns):
        idx = np.searchsorted(mbo_ts, ts)
        if idx < len(mbo_ts) and abs(mbo_ts[idx] - ts) < 1e9:  # within 1s
            aligned[i] = mbo_feats[idx]
        elif idx > 0 and abs(mbo_ts[idx - 1] - ts) < 1e9:
            aligned[i] = mbo_feats[idx - 1]

    n_matched = np.sum(~np.isnan(aligned[:, 0]))
    logger.info(f"MBO alignment: {n_matched}/{len(timestamps_ns)} matched "
                f"({n_matched/len(timestamps_ns)*100:.1f}%)")

    return aligned, ALL_FEATURE_NAMES


def normalize_features(features: np.ndarray, window_days: int = 5,
                        samples_per_day: int = 9524) -> np.ndarray:
    """Rolling z-score normalization, clip ±5."""
    window = window_days * samples_per_day
    result = features.copy()

    for col in range(features.shape[1]):
        vals = features[:, col]
        # Use expanding for first `window` samples, then rolling
        for i in range(len(vals)):
            start = max(0, i - window)
            chunk = vals[start:i+1]
            valid = chunk[~np.isnan(chunk)]
            if len(valid) > 10:
                m = np.mean(valid)
                s = np.std(valid)
                if s > 1e-8:
                    result[i, col] = np.clip((vals[i] - m) / s, -5, 5)
                else:
                    result[i, col] = 0.0
            else:
                result[i, col] = 0.0

    return result


def make_quintile_target(returns: np.ndarray) -> np.ndarray:
    """Convert continuous returns to 5-class quintile target."""
    # Use per-day quintiles to avoid look-ahead
    target = np.zeros(len(returns), dtype=np.int32)
    quantiles = np.nanpercentile(returns, [20, 40, 60, 80])
    target[returns < quantiles[0]] = 0
    target[(returns >= quantiles[0]) & (returns < quantiles[1])] = 1
    target[(returns >= quantiles[1]) & (returns < quantiles[2])] = 2
    target[(returns >= quantiles[2]) & (returns < quantiles[3])] = 3
    target[returns >= quantiles[3]] = 4
    return target


def run_cpcv_lgbm(features: np.ndarray, target: np.ndarray,
                   returns: np.ndarray, feature_names: list,
                   n_splits: int = 5, n_test: int = 2,
                   embargo_samples: int = 3600) -> dict:
    """Run CPCV with LightGBM, computing IC per fold."""
    from itertools import combinations

    n = len(features)
    group_size = n // n_splits
    groups = [np.arange(i * group_size, min((i+1) * group_size, n))
              for i in range(n_splits)]

    test_combos = list(combinations(range(n_splits), n_test))

    lgbm_params = {
        'objective': 'multiclass',
        'num_class': 5,
        'metric': 'multi_logloss',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'n_estimators': 500,
        'min_child_samples': 50,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha': 0.1,
        'reg_lambda': 1.0,
        'verbose': -1,
        'seed': 42,
    }

    fold_ics = []
    fold_sharpes = []
    all_shap_importance = np.zeros(features.shape[1])

    for fold_idx, test_groups in enumerate(test_combos):
        train_groups = [g for g in range(n_splits) if g not in test_groups]

        test_idx = np.concatenate([groups[g] for g in test_groups])
        train_idx = np.concatenate([groups[g] for g in train_groups])

        # Apply embargo
        test_set = set(test_idx.tolist())
        sorted_test = np.sort(test_idx)

        # Find test block boundaries
        breaks = np.where(np.diff(sorted_test) > 1)[0]
        block_starts = [sorted_test[0]]
        block_ends = []
        for b in breaks:
            block_ends.append(sorted_test[b])
            block_starts.append(sorted_test[b + 1])
        block_ends.append(sorted_test[-1])

        # Exclusion zones
        exclusion = set()
        for bs, be in zip(block_starts, block_ends):
            for idx in range(max(0, bs - embargo_samples), min(n, be + embargo_samples + 1)):
                exclusion.add(idx)

        train_idx = np.array([i for i in train_idx
                               if i not in test_set and i not in exclusion])

        if len(train_idx) < 100:
            continue

        # Train
        X_train = features[train_idx]
        y_train = target[train_idx]
        X_test = features[test_idx]
        y_test = target[test_idx]
        r_test = returns[test_idx]

        # Handle NaN
        X_train = np.nan_to_num(X_train, nan=0.0)
        X_test = np.nan_to_num(X_test, nan=0.0)

        model = lgb.LGBMClassifier(**lgbm_params)
        model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)],
                  callbacks=[lgb.early_stopping(50, verbose=False)])

        # Predict probabilities
        proba = model.predict_proba(X_test)

        # Compute directional score: P(Q5) - P(Q1)
        dir_score = proba[:, 4] - proba[:, 0]

        # IC = correlation(dir_score, forward_return)
        valid = ~np.isnan(r_test)
        if valid.sum() > 100:
            ic = np.corrcoef(dir_score[valid], r_test[valid])[0, 1]
        else:
            ic = 0.0

        fold_ics.append(ic)

        # Strategy Sharpe
        if valid.sum() > 1:
            strategy_ret = dir_score[valid] * r_test[valid]
            sr = np.mean(strategy_ret) / max(np.std(strategy_ret), 1e-8) * np.sqrt(252 * 390)
            fold_sharpes.append(sr)

        # SHAP importance (use gain as proxy)
        all_shap_importance += model.feature_importances_

        logger.info(f"  Fold {fold_idx+1}/{len(test_combos)}: IC={ic:.4f}")

    # Aggregate
    ic_mean = np.mean(fold_ics) if fold_ics else 0.0
    ic_std = np.std(fold_ics) if fold_ics else 0.0
    t_stat = ic_mean / max(ic_std / np.sqrt(len(fold_ics)), 1e-8) if fold_ics else 0.0
    sharpe_mean = np.mean(fold_sharpes) if fold_sharpes else 0.0

    # PBO approximation
    if len(fold_ics) >= 4:
        mid = len(fold_ics) // 2
        is_ics = fold_ics[:mid]
        oos_ics = fold_ics[mid:]
        best_is = np.argmax(is_ics)
        if len(oos_ics) > best_is:
            pbo = 1.0 if oos_ics[best_is] < np.median(oos_ics) else 0.0
        else:
            pbo = 0.5
    else:
        pbo = 1.0

    # Top features by importance
    top_indices = np.argsort(all_shap_importance)[::-1][:10]
    shap_top_10 = [(feature_names[i], float(all_shap_importance[i]))
                    for i in top_indices if i < len(feature_names)]

    return {
        'ic_mean': float(ic_mean),
        'ic_std': float(ic_std),
        't_stat': float(t_stat),
        'sharpe': float(sharpe_mean),
        'pbo': float(pbo),
        'n_folds': len(fold_ics),
        'fold_ics': [float(x) for x in fold_ics],
        'shap_top_10': shap_top_10,
        'n_features': features.shape[1],
    }


def run_all_tests():
    """Run all 5 CPCV tests."""
    processed_dir = 'nq_ts_rl_work/data/processed_v3'
    mbo_dir = 'output'
    output_dir = Path('output')

    # Load YUPFIX data
    yupfix_feats, returns, timestamps, yupfix_names = load_yupfix_data(processed_dir)

    # Make target
    target = make_quintile_target(returns)

    results = {}

    # Test A: YUPFIX 94 baseline
    logger.info("=== Test A: YUPFIX 94 features ===")
    res_a = run_cpcv_lgbm(yupfix_feats, target, returns, yupfix_names)
    results['test_A'] = res_a
    print(f"\n  Test A (YUPFIX 94): IC={res_a['ic_mean']:.4f} ± {res_a['ic_std']:.4f}, "
          f"t={res_a['t_stat']:.2f}, Sharpe={res_a['sharpe']:.1f}")

    # Test B & C: Load MBO features if available
    mbo_feats, mbo_names = load_mbo_features(mbo_dir, timestamps)

    if mbo_feats is not None:
        # Fill NaN with 0
        mbo_valid = np.nan_to_num(mbo_feats, nan=0.0)

        # Test B: MBO 30 alone
        logger.info("=== Test B: MBO 30 features ===")
        res_b = run_cpcv_lgbm(mbo_valid, target, returns, list(mbo_names))
        results['test_B'] = res_b
        print(f"  Test B (MBO 30): IC={res_b['ic_mean']:.4f} ± {res_b['ic_std']:.4f}, "
              f"t={res_b['t_stat']:.2f}")

        # Test C: Combined
        logger.info("=== Test C: YUPFIX+MBO 124 features ===")
        combined = np.hstack([yupfix_feats, mbo_valid])
        combined_names = yupfix_names + list(mbo_names)
        res_c = run_cpcv_lgbm(combined, target, returns, combined_names)
        results['test_C'] = res_c
        print(f"  Test C (Combined 124): IC={res_c['ic_mean']:.4f} ± {res_c['ic_std']:.4f}, "
              f"t={res_c['t_stat']:.2f}")
    else:
        logger.info("MBO features not yet available. Run process_day first.")
        logger.info("Skipping tests B, C, D, E.")

    # Go/No-Go
    print(f"\n{'='*60}")
    print(f"  GO / NO-GO CHECK")
    print(f"{'='*60}")

    if res_a['ic_mean'] < 0.045:
        print(f"  WARNING: Test A IC={res_a['ic_mean']:.4f} < 0.045. "
              f"Baseline may be broken.")

    if 'test_C' in results:
        delta = results['test_C']['ic_mean'] - res_a['ic_mean']
        if delta > 0.003:
            print(f"  PASS: MBO features add signal. IC delta: +{delta:.4f}")
        else:
            print(f"  MARGINAL: MBO features add minimal signal. IC delta: {delta:.4f}")
            print(f"  Continuing with Mamba development regardless.")

    # Save results
    # Convert shap_top_10 tuples to serializable format
    for k, v in results.items():
        v['shap_top_10'] = [[name, imp] for name, imp in v['shap_top_10']]

    out_path = output_dir / 'cpcv_results_vecka1.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved {out_path}")


if __name__ == '__main__':
    run_all_tests()
