"""
Full CPCV validation + backtest after A2 features are built for all days.

1. Load all 147 days: v3 (94) + actor top-15 features
2. Vol-gate: top 20% predicted MFE
3. CPCV(5,2) on combined 109 features → directional_mfe
4. If IC > 0.025 + t > 3.0 + PBO < 0.10: run backtest
5. Backtest: vol-gate + direction signal, entry at signal, exit 300s, cost 1.5 RT

Also runs: actor-only (15) and YUPFIX-only (94) for comparison.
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
A2_DIR = Path('output/actor_features_a2_v2')
TICK_SIZE = 0.25
HORIZON_BARS = 3000
STEP_BARS = 10

TOP15_FEATURES = [
    'a2_actor_16_size_anomaly', 'a2_actor_11_net_flow_30s',
    'a2_actor_07_intensity', 'a2_actor_07_activation_change',
    'a2_actor_09_net_flow_30s', 'v3_dofi_trade_norm_100ms',
    'v3_dofi_trade_100ms', 'a2_actor_07_active_now',
    'a2_actor_09_intensity', 'a2_actor_07_net_flow_30s',
    'a2_actor_14_net_flow_30s', 'a2_actor_02_net_flow_30s',
    'a2_actor_06_intensity', 'v3_dofi_trade_norm_500ms',
    'a2_actor_08_net_flow_30s',
]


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
        fut = mid[t + check_points]
        ok = fut > 0
        if ok.sum() == 0:
            continue
        diffs = (fut[ok] - m0) / TICK_SIZE
        mfe_up[i] = float(np.max(diffs))
        mfe_down[i] = float(np.max(-diffs))
    return mfe_up, mfe_down


def train_vol_model(proc_files):
    import lightgbm as lgb
    print("Training vol model...")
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
    X = np.vstack(all_X); y = np.concatenate(all_y)
    params = {'objective': 'regression', 'metric': 'mae', 'num_leaves': 31,
              'learning_rate': 0.05, 'feature_fraction': 0.8,
              'bagging_fraction': 0.8, 'bagging_freq': 1, 'verbose': -1, 'n_jobs': 4}
    model = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=100)
    print(f"  {len(X):,} samples, IC={spearmanr(model.predict(X), y)[0]:.4f}")
    return model


def align_1s(feat_df, pp_ts):
    feat_ts = feat_df['timestamp_ns'].values.astype(np.int64)
    idx = np.searchsorted(feat_ts, pp_ts, side='right') - 1
    return np.clip(idx, 0, len(feat_ts) - 1)


def load_all_days(proc_files, vol_model):
    feat_names_v3 = list(np.load(proc_files[0], allow_pickle=True)['v3_feature_names'])

    # Parse top15 sources
    a2_cols = [f.replace('a2_', '') for f in TOP15_FEATURES if f.startswith('a2_')]
    v3_cols = [f.replace('v3_', '') for f in TOP15_FEATURES if f.startswith('v3_')]
    v3_idx = [feat_names_v3.index(c) for c in v3_cols if c in feat_names_v3]

    all_X_actor, all_X_v3, all_dir_mfe, all_pred_mfe, all_day, all_fwd5min = [], [], [], [], [], []
    a2_coverage = 0

    for di, pf in enumerate(proc_files):
        date = pf.stem
        d = np.load(pf, allow_pickle=True)
        mid = d['mid'].astype(np.float64)
        pp = d['prediction_points'].astype(np.int64)
        bar_ts = d['bar_ts'].astype(np.int64)
        X_v3 = d['v3_features_sampled'].astype(np.float32)
        fwd_5min = d['fwd_ret_ticks_5min'].astype(np.float64)

        mfe_up, mfe_down = compute_mfe(mid, pp)
        dir_mfe = mfe_up - mfe_down
        mfe_total = mfe_up + mfe_down
        valid = np.isfinite(mfe_total) & np.isfinite(dir_mfe) & np.all(np.isfinite(X_v3), axis=1)

        pred_mfe = np.full(len(pp), np.nan)
        if valid.sum() > 0:
            pred_mfe[valid] = vol_model.predict(X_v3[valid])

        pp_ts = bar_ts[pp]

        # Build actor features
        actor_data = []
        a2_file = A2_DIR / f'actor_features_{date}.parquet'
        has_a2 = a2_file.exists()
        if has_a2:
            a2_coverage += 1
            a2 = pd.read_parquet(a2_file)
            a2_idx_arr = align_1s(a2, pp_ts)
            for c in a2_cols:
                if c in a2.columns:
                    actor_data.append(a2[c].values[a2_idx_arr].astype(np.float64))
                else:
                    actor_data.append(np.full(len(pp), np.nan))
        else:
            for _ in a2_cols:
                actor_data.append(np.full(len(pp), np.nan))

        for idx in v3_idx:
            actor_data.append(X_v3[:, idx].astype(np.float64))

        X_actor = np.column_stack(actor_data) if actor_data else np.zeros((len(pp), 0))

        vidx = np.where(valid)[0][::5]
        all_X_actor.append(X_actor[vidx])
        all_X_v3.append(X_v3[vidx])
        all_dir_mfe.append(dir_mfe[vidx])
        all_pred_mfe.append(pred_mfe[vidx])
        all_fwd5min.append(fwd_5min[vidx])
        all_day.append(np.full(len(vidx), di, dtype=np.int32))

        if (di + 1) % 30 == 0:
            print(f"  {di+1}/{len(proc_files)}, A2 coverage: {a2_coverage}")

    X_actor = np.vstack(all_X_actor).astype(np.float32)
    X_v3 = np.vstack(all_X_v3).astype(np.float32)
    dir_mfe = np.concatenate(all_dir_mfe).astype(np.float32)
    pred_mfe = np.concatenate(all_pred_mfe).astype(np.float32)
    fwd_5min = np.concatenate(all_fwd5min).astype(np.float32)
    day_ids = np.concatenate(all_day)

    actor_names = [f'a2_{c}' for c in a2_cols] + [f'v3_{feat_names_v3[i]}' for i in v3_idx]
    print(f"  Total: {len(X_actor):,} samples, A2 days: {a2_coverage}/{len(proc_files)}")
    return X_actor, X_v3, dir_mfe, pred_mfe, fwd_5min, day_ids, actor_names, feat_names_v3


def run_cpcv(X, y, day_ids, feat_names, label, highvol_mask):
    import lightgbm as lgb

    X_hv = X[highvol_mask]
    y_hv = y[highvol_mask]
    day_hv = day_ids[highvol_mask]

    valid = np.all(np.isfinite(X_hv), axis=1) & np.isfinite(y_hv)
    X_hv, y_hv, day_hv = X_hv[valid], y_hv[valid], day_hv[valid]

    n_days = int(day_hv.max()) + 1
    k, p = 5, 2
    dpf = n_days // k
    day_fold = np.zeros(n_days, dtype=np.int32)
    for f in range(k):
        day_fold[f*dpf : (f*dpf+dpf if f < k-1 else n_days)] = f

    params = {'objective': 'regression', 'metric': 'mae', 'num_leaves': 31,
              'learning_rate': 0.05, 'feature_fraction': 0.8,
              'bagging_fraction': 0.8, 'bagging_freq': 1, 'verbose': -1, 'n_jobs': 4}

    ics = []
    for test_folds in combinations(range(k), p):
        tf = set(test_folds)
        train_days = set(d for d in range(n_days) if day_fold[d] not in tf)
        test_days = set(d for d in range(n_days) if day_fold[d] in tf)
        embargo = set()
        for td in test_days:
            for ed in [td-1, td+1]:
                if 0 <= ed < n_days and ed in train_days:
                    embargo.add(ed)
        train_days -= embargo

        tr = np.isin(day_hv, list(train_days))
        te = np.isin(day_hv, list(test_days))
        if tr.sum() < 500 or te.sum() < 100:
            continue

        model = lgb.train(params, lgb.Dataset(X_hv[tr], label=y_hv[tr],
                          feature_name=feat_names, free_raw_data=True), num_boost_round=150)
        pred = model.predict(X_hv[te])
        rho, _ = spearmanr(pred, y_hv[te])
        ics.append(float(rho) if not np.isnan(rho) else 0.0)

    ics = np.array(ics)
    m, s = float(ics.mean()), float(ics.std())
    t = m / (s / np.sqrt(len(ics))) if s > 0 else 0
    pbo = float((ics < 0).mean())

    print(f"  {label:>30s}: IC={m:.4f}±{s:.4f} t={t:.2f} PBO={pbo:.2f} "
          f"valid_hv={valid.sum():,}")
    print(f"    splits: {[round(x, 4) for x in ics]}")
    return {'mean_ic': round(m, 4), 'std_ic': round(s, 4), 't_stat': round(t, 2),
            'pbo': round(pbo, 2), 'n_valid': int(valid.sum()),
            'per_split': [round(float(x), 4) for x in ics]}


def run_backtest(X_combined, dir_mfe, pred_mfe, fwd_5min, day_ids,
                 combined_names, highvol_mask):
    """Walk-forward backtest: train on first 80%, test on last 20%.
    Vol-gate + LGBM direction signal → entry, exit at 300s, cost 1.5 RT."""
    import lightgbm as lgb

    # Chronological split
    n_days = int(day_ids.max()) + 1
    train_end = int(n_days * 0.8)

    train_mask = (day_ids < train_end) & highvol_mask
    test_mask = (day_ids >= train_end) & highvol_mask

    # Valid data
    valid_tr = train_mask & np.all(np.isfinite(X_combined), axis=1) & np.isfinite(dir_mfe)
    valid_te = test_mask & np.all(np.isfinite(X_combined), axis=1) & np.isfinite(fwd_5min)

    if valid_tr.sum() < 1000 or valid_te.sum() < 100:
        print("  Backtest: insufficient data")
        return None

    # Train direction model
    params = {'objective': 'regression', 'metric': 'mae', 'num_leaves': 31,
              'learning_rate': 0.05, 'feature_fraction': 0.8,
              'bagging_fraction': 0.8, 'bagging_freq': 1, 'verbose': -1, 'n_jobs': 4}

    model = lgb.train(params, lgb.Dataset(X_combined[valid_tr], label=dir_mfe[valid_tr],
                      feature_name=combined_names, free_raw_data=True), num_boost_round=150)

    # Predict on test
    pred_dir = model.predict(X_combined[valid_te])

    # Simulate trades
    # Signal: predicted direction > threshold → long; < -threshold → short
    # Use median absolute prediction as threshold
    abs_pred = np.abs(pred_dir)
    entry_threshold = np.percentile(abs_pred, 50)  # top 50% strongest signals

    actual_fwd = fwd_5min[valid_te]  # 5-min forward return in ticks
    test_days = day_ids[valid_te]

    RT_COST = 1.5  # ticks
    trades = []
    for i in range(len(pred_dir)):
        if abs(pred_dir[i]) < entry_threshold:
            continue
        direction = 1 if pred_dir[i] > 0 else -1
        gross_pnl = direction * actual_fwd[i]  # fwd_ret already in ticks
        net_pnl = gross_pnl - RT_COST
        trades.append({'day': int(test_days[i]), 'direction': direction,
                       'gross_pnl': float(gross_pnl), 'net_pnl': float(net_pnl)})

    if len(trades) == 0:
        print("  Backtest: no trades generated")
        return None

    pnls = np.array([t['net_pnl'] for t in trades])
    gross_pnls = np.array([t['gross_pnl'] for t in trades])

    # Daily PnL
    unique_days = sorted(set(t['day'] for t in trades))
    daily_pnl = []
    daily_n_trades = []
    for d in unique_days:
        d_trades = [t for t in trades if t['day'] == d]
        daily_pnl.append(sum(t['net_pnl'] for t in d_trades))
        daily_n_trades.append(len(d_trades))

    dp = np.array(daily_pnl)
    wr = float((pnls > 0).mean())
    mean_pnl = float(pnls.mean())
    sharpe = float(dp.mean() / dp.std() * np.sqrt(252)) if dp.std() > 0 else 0
    tpd = float(np.mean(daily_n_trades))

    cum = np.cumsum(dp)
    max_dd = 0; peak = -np.inf
    for v in cum:
        if v > peak: peak = v
        if peak - v > max_dd: max_dd = peak - v

    n_test_days = len(unique_days)
    print(f"\n  BACKTEST ({n_test_days} test days, {len(trades):,} trades):")
    print(f"    PnL/trade:   {mean_pnl:.2f} ticks (gross={gross_pnls.mean():.2f})")
    print(f"    Trades/day:  {tpd:.0f}")
    print(f"    Win rate:    {wr:.1%}")
    print(f"    Sharpe:      {sharpe:.2f}")
    print(f"    Max DD:      {max_dd:.0f} ticks")
    print(f"    Total PnL:   {dp.sum():.0f} ticks over {n_test_days} days")

    return {'mean_pnl': round(mean_pnl, 2), 'gross_pnl_mean': round(float(gross_pnls.mean()), 2),
            'trades_per_day': round(tpd, 0), 'win_rate': round(wr, 4),
            'sharpe': round(sharpe, 2), 'max_dd': round(float(max_dd), 0),
            'total_pnl': round(float(dp.sum()), 0), 'n_trades': len(trades),
            'n_test_days': n_test_days}


def main():
    t0 = time.time()

    # Check A2 coverage
    a2_files = list(A2_DIR.glob('*.parquet'))
    proc_files = sorted(PROC_DIR.glob('*.npz'))
    print(f"A2 coverage: {len(a2_files)}/{len(proc_files)} days")

    if len(a2_files) < 100:
        print(f"WARNING: Only {len(a2_files)} A2 days. Results may be incomplete.")

    vol_model = train_vol_model(proc_files)

    print("\nLoading all days...")
    X_actor, X_v3, dir_mfe, pred_mfe, fwd_5min, day_ids, actor_names, v3_names = \
        load_all_days(proc_files, vol_model)

    # Vol-gate
    vp = np.isfinite(pred_mfe)
    threshold = np.percentile(pred_mfe[vp], 80)
    highvol = vp & (pred_mfe >= threshold)
    print(f"\nVol-gate: threshold={threshold:.1f}, {highvol.sum():,}/{len(highvol):,} "
          f"({highvol.mean():.1%}) pass")

    # CPCV
    print(f"\n{'='*75}")
    print(f"  CPCV(5,2) — target=directional_mfe, high-vol subset")
    print(f"  A2 coverage: {len(a2_files)} days")
    print(f"{'='*75}\n")

    r_actor = run_cpcv(X_actor, dir_mfe, day_ids, actor_names, "Actor top-15", highvol)
    r_v3 = run_cpcv(X_v3, dir_mfe, day_ids, v3_names, "YUPFIX 94", highvol)

    X_comb = np.hstack([X_v3, X_actor])
    comb_names = v3_names + actor_names
    r_comb = run_cpcv(X_comb, dir_mfe, day_ids, comb_names, "Combined 109", highvol)

    # Summary
    print(f"\n{'='*75}")
    print(f"  SUMMARY")
    print(f"{'='*75}")
    print(f"  {'Config':>25s} {'IC':>8s} {'std':>7s} {'t':>7s} {'PBO':>6s} {'gate':>8s}")
    print(f"  {'-'*25} {'-'*8} {'-'*7} {'-'*7} {'-'*6} {'-'*8}")

    gate_passed = False
    for name, r in [("Actor top-15", r_actor), ("YUPFIX 94", r_v3), ("Combined 109", r_comb)]:
        passes = abs(r['mean_ic']) > 0.025 and abs(r['t_stat']) > 3.0 and r['pbo'] < 0.10
        gate = "PASS" if passes else "FAIL"
        print(f"  {name:>25s} {r['mean_ic']:>8.4f} {r['std_ic']:>7.4f} {r['t_stat']:>7.2f} "
              f"{r['pbo']:>6.2f} {gate:>8s}")
        if name == "Combined 109" and passes:
            gate_passed = True

    # Backtest if gate passed
    bt_result = None
    if gate_passed:
        print(f"\n{'='*75}")
        print(f"  BACKTEST — Combined 109, vol-gate, walk-forward")
        print(f"{'='*75}")
        bt_result = run_backtest(X_comb, dir_mfe, pred_mfe, fwd_5min, day_ids,
                                  comb_names, highvol)
    else:
        print(f"\n  Gate NOT passed — skipping backtest.")

    print(f"\n  Total: {time.time()-t0:.0f}s")

    out = Path('output')
    json.dump({
        'a2_coverage': len(a2_files),
        'actor_top15': r_actor, 'yupfix_94': r_v3, 'combined_109': r_comb,
        'gate_passed': gate_passed,
        'backtest': bt_result,
    }, open(out / 'cpcv_full_validation.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
