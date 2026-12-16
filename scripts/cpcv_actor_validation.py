"""
CPCV validation of top-15 actor/L3 features on high-vol subset.
1. Select top-15 by |IC| × |t-stat| from screening
2. Build features on all days
3. CPCV(5,2) with vol-gate (top 20% predicted MFE)
4. Compare: actor-only vs YUPFIX-only vs combined
5. PBO (probability of backtest overfitting)
"""
import sys
import time
import json
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
from scipy.stats import spearmanr

sys.stdout.reconfigure(line_buffering=True)

PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
MBO_DIR = Path('output')
A2_DIR = Path('output/actor_features_a2')
TICK_SIZE = 0.25
HORIZON_BARS = 3000
STEP_BARS = 10


def select_top15():
    """Load screening results, rank by |IC|×|t|, return top 15."""
    results = json.load(open(MBO_DIR / 'l3_highvol_screen_results.json'))
    scored = []
    for fname, r in results.items():
        score = abs(r['mean_ic']) * abs(r['t_stat'])
        scored.append((fname, score, r['mean_ic'], r['t_stat']))
    scored.sort(key=lambda x: x[1], reverse=True)

    top15 = scored[:15]
    print("Top-15 features (sorted by |IC|×|t-stat|):")
    print(f"  {'Feature':>45s} {'IC':>8s} {'t':>7s} {'score':>8s}")
    print(f"  {'-'*45} {'-'*8} {'-'*7} {'-'*8}")
    names = []
    for fname, score, ic, t in top15:
        print(f"  {fname:>45s} {ic:>8.4f} {t:>7.2f} {score:>8.4f}")
        names.append(fname)
    return names


def compute_mfe(mid, pp):
    n_mid = len(mid)
    n_pp = len(pp)
    mfe_up = np.full(n_pp, np.nan)
    mfe_down = np.full(n_pp, np.nan)
    check_points = np.arange(STEP_BARS, HORIZON_BARS + 1, STEP_BARS)
    for i in range(n_pp):
        t = int(pp[i])
        if t + HORIZON_BARS >= n_mid or mid[t] <= 0:
            continue
        m0 = mid[t]
        indices = t + check_points
        fut = mid[indices]
        ok = fut > 0
        if ok.sum() == 0:
            continue
        diffs = (fut[ok] - m0) / TICK_SIZE
        mfe_up[i] = float(np.max(diffs))
        mfe_down[i] = float(np.max(-diffs))
    return mfe_up, mfe_down


def train_vol_model(proc_files):
    """Train LGBM to predict mfe_total."""
    import lightgbm as lgb
    print("\nTraining vol model...")
    all_X, all_y = [], []
    for di, pf in enumerate(proc_files):
        d = np.load(pf, allow_pickle=True)
        mid = d['mid'].astype(np.float64)
        pp = d['prediction_points'].astype(np.int64)
        X = d['v3_features_sampled'].astype(np.float32)
        mfe_up, mfe_down = compute_mfe(mid, pp)
        mfe_total = mfe_up + mfe_down
        valid = np.isfinite(mfe_total) & np.all(np.isfinite(X), axis=1)
        vidx = np.where(valid)[0][::15]
        all_X.append(X[vidx])
        all_y.append(mfe_total[vidx])
        if (di + 1) % 30 == 0:
            print(f"  {di+1}/{len(proc_files)}")
    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    params = {
        'objective': 'regression', 'metric': 'mae',
        'num_leaves': 31, 'learning_rate': 0.05,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbose': -1, 'n_jobs': 4,
    }
    model = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=100)
    print(f"  Vol model: {len(X):,} samples, in-sample IC={spearmanr(model.predict(X), y)[0]:.4f}")
    return model


def align_1s_to_pp(feature_df, pp_ts_ns):
    """Align 1s-cadence features to prediction point timestamps."""
    feat_ts = feature_df['timestamp_ns'].values.astype(np.int64)
    indices = np.searchsorted(feat_ts, pp_ts_ns, side='right') - 1
    indices = np.clip(indices, 0, len(feat_ts) - 1)
    return indices


def load_all_days(proc_files, top15_names, vol_model):
    """Load all days: v3 features, L3 features, MFE targets, vol-gate."""
    feat_names_v3 = list(np.load(proc_files[0], allow_pickle=True)['v3_feature_names'])

    # Classify top15 by source
    mbo_cols = [f.replace('mbo_', '') for f in top15_names if f.startswith('mbo_')]
    a2_cols = [f.replace('a2_', '') for f in top15_names if f.startswith('a2_')]
    v3_cols = [f.replace('v3_', '') for f in top15_names if f.startswith('v3_')]
    v3_indices = [feat_names_v3.index(c) for c in v3_cols if c in feat_names_v3]

    print(f"\n  Sources: {len(mbo_cols)} MBO, {len(a2_cols)} A2, {len(v3_cols)} v3")

    all_X_actor = []      # top-15 actor/L3 features
    all_X_v3 = []         # 94 YUPFIX features
    all_dir_mfe = []
    all_mfe_total = []
    all_pred_mfe = []
    all_day_ids = []
    actual_top15_names = []
    built_names = False

    for di, pf in enumerate(proc_files):
        date = pf.stem
        d = np.load(pf, allow_pickle=True)
        mid = d['mid'].astype(np.float64)
        pp = d['prediction_points'].astype(np.int64)
        bar_ts = d['bar_ts'].astype(np.int64)
        X_v3 = d['v3_features_sampled'].astype(np.float32)
        pp_ts = bar_ts[pp]

        mfe_up, mfe_down = compute_mfe(mid, pp)
        dir_mfe = mfe_up - mfe_down
        mfe_total = mfe_up + mfe_down

        # Vol prediction
        valid_base = np.isfinite(mfe_total) & np.isfinite(dir_mfe) & np.all(np.isfinite(X_v3), axis=1)
        pred_mfe = np.full(len(pp), np.nan)
        if valid_base.sum() > 0:
            pred_mfe[valid_base] = vol_model.predict(X_v3[valid_base])

        # Build actor feature matrix
        actor_cols_data = []
        col_names = []

        # MBO features
        mbo_file = MBO_DIR / f'mbo_features_{date}.parquet'
        if mbo_file.exists() and len(mbo_cols) > 0:
            mbo = pd.read_parquet(mbo_file)
            mbo_idx = align_1s_to_pp(mbo, pp_ts)
            for c in mbo_cols:
                if c in mbo.columns:
                    actor_cols_data.append(mbo[c].values[mbo_idx].astype(np.float64))
                    if not built_names:
                        col_names.append(f'mbo_{c}')
                else:
                    actor_cols_data.append(np.zeros(len(pp)))
                    if not built_names:
                        col_names.append(f'mbo_{c}')

        # A2 features
        a2_file = A2_DIR / f'actor_features_{date}.parquet'
        if a2_file.exists() and len(a2_cols) > 0:
            a2 = pd.read_parquet(a2_file)
            a2_idx = align_1s_to_pp(a2, pp_ts)
            for c in a2_cols:
                if c in a2.columns:
                    actor_cols_data.append(a2[c].values[a2_idx].astype(np.float64))
                    if not built_names:
                        col_names.append(f'a2_{c}')
                else:
                    actor_cols_data.append(np.zeros(len(pp)))
                    if not built_names:
                        col_names.append(f'a2_{c}')
        elif len(a2_cols) > 0:
            # No A2 file — fill with NaN
            for c in a2_cols:
                actor_cols_data.append(np.full(len(pp), np.nan))
                if not built_names:
                    col_names.append(f'a2_{c}')

        # V3 subset
        for idx in v3_indices:
            actor_cols_data.append(X_v3[:, idx].astype(np.float64))
            if not built_names:
                col_names.append(f'v3_{feat_names_v3[idx]}')

        if not built_names:
            actual_top15_names = col_names
            built_names = True

        X_actor = np.column_stack(actor_cols_data) if actor_cols_data else np.zeros((len(pp), 0))

        # Subsample every 5th for speed
        vidx = np.where(valid_base)[0][::5]
        all_X_actor.append(X_actor[vidx])
        all_X_v3.append(X_v3[vidx])
        all_dir_mfe.append(dir_mfe[vidx])
        all_mfe_total.append(mfe_total[vidx])
        all_pred_mfe.append(pred_mfe[vidx])
        all_day_ids.append(np.full(len(vidx), di, dtype=np.int32))

        if (di + 1) % 30 == 0:
            print(f"  {di+1}/{len(proc_files)}")

    X_actor = np.vstack(all_X_actor).astype(np.float32)
    X_v3 = np.vstack(all_X_v3).astype(np.float32)
    dir_mfe = np.concatenate(all_dir_mfe).astype(np.float32)
    mfe_total = np.concatenate(all_mfe_total).astype(np.float32)
    pred_mfe = np.concatenate(all_pred_mfe).astype(np.float32)
    day_ids = np.concatenate(all_day_ids)

    print(f"  Total: {len(X_actor):,} samples, {X_actor.shape[1]} actor features, {X_v3.shape[1]} v3 features")
    return X_actor, X_v3, dir_mfe, mfe_total, pred_mfe, day_ids, actual_top15_names, feat_names_v3


def run_cpcv(X, y, day_ids, feat_names, label, highvol_mask):
    """CPCV(5,2) LGBM regression on high-vol subset. Returns IC stats + PBO."""
    import lightgbm as lgb

    # Apply high-vol filter
    X_hv = X[highvol_mask]
    y_hv = y[highvol_mask]
    day_hv = day_ids[highvol_mask]

    # Remove NaN rows
    valid = np.all(np.isfinite(X_hv), axis=1) & np.isfinite(y_hv)
    X_hv = X_hv[valid]
    y_hv = y_hv[valid]
    day_hv = day_hv[valid]

    n = len(X_hv)
    n_days = int(day_hv.max()) + 1
    k, p = 5, 2

    days_per_fold = n_days // k
    day_fold = np.zeros(n_days, dtype=np.int32)
    for f in range(k):
        s = f * days_per_fold
        e = s + days_per_fold if f < k - 1 else n_days
        day_fold[s:e] = f

    sample_fold = day_fold[day_hv]
    splits = list(combinations(range(k), p))

    params = {
        'objective': 'regression', 'metric': 'mae',
        'num_leaves': 31, 'learning_rate': 0.05,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbose': -1, 'n_jobs': 4,
    }

    ics = []
    for si, test_folds in enumerate(splits):
        test_fold_set = set(test_folds)
        train_fold_set = set(range(k)) - test_fold_set

        train_days = set(d for d in range(n_days) if day_fold[d] in train_fold_set)
        test_days = set(d for d in range(n_days) if day_fold[d] in test_fold_set)

        # Embargo: remove adjacent days
        embargo = set()
        for td in test_days:
            for ed in [td-1, td+1]:
                if 0 <= ed < n_days and ed in train_days:
                    embargo.add(ed)
        train_days -= embargo

        train_mask = np.isin(day_hv, list(train_days))
        test_mask = np.isin(day_hv, list(test_days))

        if train_mask.sum() < 500 or test_mask.sum() < 100:
            continue

        dtrain = lgb.Dataset(X_hv[train_mask], label=y_hv[train_mask],
                             feature_name=feat_names, free_raw_data=True)
        model = lgb.train(params, dtrain, num_boost_round=150)
        pred = model.predict(X_hv[test_mask])
        rho, _ = spearmanr(pred, y_hv[test_mask])
        ic = float(rho) if not np.isnan(rho) else 0.0
        ics.append(ic)

    ics = np.array(ics)
    mean_ic = float(ics.mean())
    std_ic = float(ics.std())
    t_stat = mean_ic / (std_ic / np.sqrt(len(ics))) if std_ic > 0 else 0

    # PBO: fraction of splits with IC < 0
    pbo = float((ics < 0).mean())

    print(f"  {label:>30s}: IC={mean_ic:.4f} ± {std_ic:.4f}  t={t_stat:.2f}  "
          f"PBO={pbo:.2f}  n={n:,} hv_samples={highvol_mask.sum():,}")
    print(f"    per-split: {[round(x, 4) for x in ics]}")

    return {
        'mean_ic': round(mean_ic, 4), 'std_ic': round(std_ic, 4),
        't_stat': round(t_stat, 2), 'pbo': round(pbo, 2),
        'n_samples': int(highvol_mask.sum()), 'per_split': [round(x, 4) for x in ics],
    }


def main():
    t0 = time.time()

    # Step 1: Select top-15
    top15_names = select_top15()

    # Step 2: Load all data
    proc_files = sorted(PROC_DIR.glob('*.npz'))
    vol_model = train_vol_model(proc_files)

    print("\nLoading all days with actor features...")
    X_actor, X_v3, dir_mfe, mfe_total, pred_mfe, day_ids, actual_names, v3_names = \
        load_all_days(proc_files, top15_names, vol_model)

    # Step 3: Apply vol-gate (top 20%)
    valid_pred = np.isfinite(pred_mfe)
    threshold = np.percentile(pred_mfe[valid_pred], 80)
    highvol = valid_pred & (pred_mfe >= threshold)
    print(f"\nVol-gate: threshold={threshold:.1f} ticks, {highvol.sum():,}/{len(highvol):,} "
          f"({highvol.mean():.1%}) pass")

    # Step 4: CPCV
    print(f"\n{'='*75}")
    print(f"  CPCV(5,2) VALIDATION — target = directional_mfe, high-vol subset")
    print(f"{'='*75}\n")

    # A: Actor-only (top-15)
    r_actor = run_cpcv(X_actor, dir_mfe, day_ids, actual_names,
                       "Actor top-15", highvol)

    # B: YUPFIX 94
    r_v3 = run_cpcv(X_v3, dir_mfe, day_ids, v3_names,
                     "YUPFIX 94", highvol)

    # C: Combined (94 + 15 = 109)
    X_combined = np.hstack([X_v3, X_actor])
    combined_names = v3_names + actual_names
    r_combined = run_cpcv(X_combined, dir_mfe, day_ids, combined_names,
                          "Combined (94+15)", highvol)

    # Summary
    print(f"\n{'='*75}")
    print(f"  SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Config':>25s} {'IC':>8s} {'std':>7s} {'t':>7s} {'PBO':>6s} {'verdict':>10s}")
    print(f"  {'-'*25} {'-'*8} {'-'*7} {'-'*7} {'-'*6} {'-'*10}")

    for name, r in [("Actor top-15", r_actor), ("YUPFIX 94", r_v3), ("Combined 109", r_combined)]:
        verdict = "PASS" if abs(r['mean_ic']) > 0.05 and abs(r['t_stat']) > 3.0 else "FAIL"
        print(f"  {name:>25s} {r['mean_ic']:>8.4f} {r['std_ic']:>7.4f} {r['t_stat']:>7.2f} "
              f"{r['pbo']:>6.2f} {verdict:>10s}")

    # Synergy check
    if r_combined['mean_ic'] > max(r_actor['mean_ic'], r_v3['mean_ic']):
        print(f"\n  Synergy: combined IC ({r_combined['mean_ic']:.4f}) > "
              f"best individual ({max(r_actor['mean_ic'], r_v3['mean_ic']):.4f})")
    else:
        print(f"\n  No synergy: combined not better than best individual.")

    print(f"\n  Total: {time.time()-t0:.0f}s")

    out = Path('output')
    json.dump({'actor_top15': r_actor, 'yupfix_94': r_v3, 'combined_109': r_combined,
               'top15_features': actual_names, 'vol_threshold': round(float(threshold), 1)},
              open(out / 'cpcv_actor_validation.json', 'w'), indent=2)
    print(f"  Saved to {out / 'cpcv_actor_validation.json'}")


if __name__ == '__main__':
    main()
