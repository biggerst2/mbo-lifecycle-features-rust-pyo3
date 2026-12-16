#!/usr/bin/env python3
"""
Trading pipeline: Vol-gate + Direction backtest.

Step 1 (Vol-gate):
  - Train LGBM on 94 features → predicted MFE (up + down)
  - predicted_mfe_total = pred_mfe_up + pred_mfe_down
  - Flag top-20% as 'high_vol'
  - Verify ~1500-2000 flagged points per day

Step 2 (Backtest):
  - Filter to high_vol prediction points
  - Direction placeholder: sign(pred_mfe_up - pred_mfe_down)
  - Entry at signal, exit at 300s (3000 bars) or hard stop -15 ticks
  - PnL per trade with 1.5 ticks RT cost
  - Report: WR, Sharpe, trades/day, max DD
  - Run on held-out (last 24 days)
"""

import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import lightgbm as lgb
from scipy.stats import spearmanr

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('vol_gate')

PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
OUTPUT_DIR = Path('output/vol_gate')
TICK_SIZE = 0.25
TICK_VALUE = 5.0  # $5 per tick for NQ
HORIZON_BARS = 3000  # 5 min at 100ms
MFE_STEP = 10        # sample every 1s within horizon
COST_TICKS = 1.5     # round-trip cost
STOP_TICKS = 15      # hard stop loss
EXIT_BARS = 3000     # 300s = 5 min fixed exit
N_HOLDOUT = 24       # last 24 days
VOL_PERCENTILE = 80  # top 20%
MIN_BARS_BETWEEN_TRADES = 300  # 30s cooldown


# ─────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────
def compute_mfe(mid, pp):
    """Compute MFE up and down for each prediction point."""
    n_mid = len(mid)
    n_pp = len(pp)
    mfe_up = np.full(n_pp, np.nan)
    mfe_down = np.full(n_pp, np.nan)
    check_points = np.arange(MFE_STEP, HORIZON_BARS + 1, MFE_STEP)

    for i in range(n_pp):
        t = int(pp[i])
        if t + HORIZON_BARS >= n_mid or mid[t] <= 0:
            continue
        m0 = mid[t]
        indices = t + check_points
        valid = indices < n_mid
        if not valid.all():
            indices = indices[valid]
        future_mid = mid[indices]
        vp = future_mid > 0
        if vp.sum() == 0:
            continue
        diffs = (future_mid[vp] - m0) / TICK_SIZE
        mfe_up[i] = float(np.max(diffs))
        mfe_down[i] = float(np.max(-diffs))

    return mfe_up, mfe_down


def load_day(npz_path):
    """Load one day: features, mid, prediction points, MFE targets."""
    d = np.load(npz_path, allow_pickle=True)
    mid = d['mid'].astype(np.float64)
    pp = d['prediction_points'].astype(np.int64)
    X = d['v3_features_sampled'].astype(np.float32)
    names = list(d['v3_feature_names'])
    bar_ts = d['bar_ts']

    mfe_up, mfe_down = compute_mfe(mid, pp)

    # Filter valid
    valid = np.isfinite(mfe_up) & np.isfinite(mfe_down)
    valid &= np.all(np.isfinite(X), axis=1)

    return {
        'date': npz_path.stem,
        'X': X[valid],
        'mfe_up': mfe_up[valid],
        'mfe_down': mfe_down[valid],
        'pp': pp[valid],
        'mid': mid,
        'bar_ts': bar_ts,
        'feature_names': names,
        'n_valid': int(valid.sum()),
        'n_total': len(pp),
    }


def load_all():
    """Load all days split into train and held-out."""
    files = sorted(PROC_DIR.glob('*.npz'))
    train_files = files[:-N_HOLDOUT]
    test_files = files[-N_HOLDOUT:]

    logger.info(f"Train: {len(train_files)} days ({train_files[0].stem}-{train_files[-1].stem})")
    logger.info(f"Test:  {len(test_files)} days ({test_files[0].stem}-{test_files[-1].stem})")

    def load_set(file_list, label):
        days = []
        t0 = time.time()
        for i, f in enumerate(file_list):
            days.append(load_day(f))
            if (i + 1) % 20 == 0:
                logger.info(f"  {label}: {i+1}/{len(file_list)} loaded")
        logger.info(f"  {label}: {len(file_list)} days in {time.time()-t0:.0f}s")
        return days

    train_days = load_set(train_files, "Train")
    test_days = load_set(test_files, "Test")
    return train_days, test_days


# ─────────────────────────────────────────────────────────────────
# Step 1: Vol-gate (LGBM MFE prediction)
# ─────────────────────────────────────────────────────────────────
def train_mfe_models(train_days):
    """Train LGBM for mfe_up and mfe_down on training data."""
    X_all = np.vstack([d['X'] for d in train_days])
    mfe_up_all = np.concatenate([d['mfe_up'] for d in train_days])
    mfe_down_all = np.concatenate([d['mfe_down'] for d in train_days])
    feat_names = train_days[0]['feature_names']

    logger.info(f"Training MFE models on {len(X_all):,} samples, {len(feat_names)} features")

    params = {
        'objective': 'regression',
        'metric': 'mae',
        'num_leaves': 31,
        'learning_rate': 0.05,
        'feature_fraction': 0.8,
        'bagging_fraction': 0.8,
        'bagging_freq': 1,
        'verbose': -1,
        'n_jobs': -1,
    }

    # Train mfe_up model
    t0 = time.time()
    dtrain_up = lgb.Dataset(X_all, label=mfe_up_all, feature_name=feat_names)
    model_up = lgb.train(params, dtrain_up, num_boost_round=150)
    logger.info(f"  mfe_up model trained in {time.time()-t0:.0f}s")

    # Train mfe_down model
    t0 = time.time()
    dtrain_down = lgb.Dataset(X_all, label=mfe_down_all, feature_name=feat_names)
    model_down = lgb.train(params, dtrain_down, num_boost_round=150)
    logger.info(f"  mfe_down model trained in {time.time()-t0:.0f}s")

    return model_up, model_down


def apply_vol_gate(model_up, model_down, days, percentile=VOL_PERCENTILE):
    """Predict MFE and flag top-20% as high_vol per day."""
    results = []

    for day in days:
        X = day['X']
        pred_up = model_up.predict(X)
        pred_down = model_down.predict(X)
        pred_total = pred_up + pred_down

        # Per-day percentile threshold (top 20%)
        threshold = np.percentile(pred_total, percentile)
        high_vol = pred_total >= threshold

        results.append({
            'date': day['date'],
            'pred_up': pred_up,
            'pred_down': pred_down,
            'pred_total': pred_total,
            'high_vol': high_vol,
            'pp': day['pp'],
            'mid': day['mid'],
            'bar_ts': day['bar_ts'],
            'n_flagged': int(high_vol.sum()),
            'n_total': len(X),
            'threshold': float(threshold),
        })

    return results


# ─────────────────────────────────────────────────────────────────
# Step 2: Backtest
# ─────────────────────────────────────────────────────────────────
def backtest_day(gate_result):
    """Backtest one day: high_vol filter + direction signal + exits."""
    date = gate_result['date']
    mid = gate_result['mid']
    pp = gate_result['pp']
    high_vol = gate_result['high_vol']
    pred_up = gate_result['pred_up']
    pred_down = gate_result['pred_down']
    n_mid = len(mid)

    # Filter to high_vol prediction points
    hv_mask = high_vol
    hv_pp = pp[hv_mask]
    hv_pred_up = pred_up[hv_mask]
    hv_pred_down = pred_down[hv_mask]

    if len(hv_pp) == 0:
        return {'date': date, 'trades': [], 'n_signals': 0}

    # Direction placeholder: sign(pred_mfe_up - pred_mfe_down)
    # positive = expect more upside, go long; negative = go short
    directional_mfe = hv_pred_up - hv_pred_down
    direction = np.sign(directional_mfe)  # +1 long, -1 short

    trades = []
    last_exit_bar = -MIN_BARS_BETWEEN_TRADES  # cooldown

    for i in range(len(hv_pp)):
        entry_bar = int(hv_pp[i])

        # Cooldown check
        if entry_bar < last_exit_bar + MIN_BARS_BETWEEN_TRADES:
            continue

        # Skip if too close to end of day
        if entry_bar + EXIT_BARS >= n_mid:
            continue

        if mid[entry_bar] <= 0:
            continue

        d = direction[i]
        if d == 0:
            continue

        entry_price = mid[entry_bar]

        # Simulate bar-by-bar: check stop or time exit
        exit_bar = None
        exit_price = None
        exit_reason = None

        for dt in range(1, EXIT_BARS + 1):
            b = entry_bar + dt
            if b >= n_mid or mid[b] <= 0:
                continue

            # PnL in ticks at this bar
            pnl_ticks = d * (mid[b] - entry_price) / TICK_SIZE

            # Hard stop: -15 ticks
            if pnl_ticks <= -STOP_TICKS:
                exit_bar = b
                exit_price = mid[b]
                exit_reason = 'stop'
                break

        # Time exit if no stop hit
        if exit_bar is None:
            exit_bar = entry_bar + EXIT_BARS
            if exit_bar < n_mid and mid[exit_bar] > 0:
                exit_price = mid[exit_bar]
                exit_reason = 'time'
            else:
                continue

        # PnL
        gross_pnl_ticks = d * (exit_price - entry_price) / TICK_SIZE
        net_pnl_ticks = gross_pnl_ticks - COST_TICKS
        hold_bars = exit_bar - entry_bar
        hold_seconds = hold_bars * 0.1

        trades.append({
            'entry_bar': entry_bar,
            'exit_bar': exit_bar,
            'direction': int(d),
            'entry_price': float(entry_price),
            'exit_price': float(exit_price),
            'gross_pnl_ticks': float(gross_pnl_ticks),
            'net_pnl_ticks': float(net_pnl_ticks),
            'net_pnl_dollars': float(net_pnl_ticks * TICK_VALUE),
            'hold_seconds': float(hold_seconds),
            'exit_reason': exit_reason,
            'pred_mfe_total': float(gate_result['pred_total'][hv_mask][i]),
            'directional_mfe': float(directional_mfe[i]),
        })

        last_exit_bar = exit_bar

    return {'date': date, 'trades': trades, 'n_signals': len(hv_pp)}


def compute_metrics(all_day_results):
    """Compute aggregate backtest metrics."""
    all_trades = []
    daily_pnl = []
    daily_trades = []

    for dr in all_day_results:
        trades = dr['trades']
        daily_trades.append(len(trades))
        if trades:
            day_pnl = sum(t['net_pnl_ticks'] for t in trades)
            daily_pnl.append(day_pnl)
            all_trades.extend(trades)
        else:
            daily_pnl.append(0.0)

    if not all_trades:
        return {'error': 'no trades'}

    net_pnls = np.array([t['net_pnl_ticks'] for t in all_trades])
    gross_pnls = np.array([t['gross_pnl_ticks'] for t in all_trades])
    holds = np.array([t['hold_seconds'] for t in all_trades])
    directions = np.array([t['direction'] for t in all_trades])
    exits = [t['exit_reason'] for t in all_trades]

    # Win rate
    wins = (net_pnls > 0).sum()
    wr = wins / len(net_pnls)

    # Sharpe (daily)
    daily_pnl_arr = np.array(daily_pnl)
    if daily_pnl_arr.std() > 0:
        daily_sharpe = daily_pnl_arr.mean() / daily_pnl_arr.std() * np.sqrt(252)
    else:
        daily_sharpe = 0.0

    # Max drawdown (cumulative PnL)
    cum_pnl = np.cumsum(net_pnls)
    peak = np.maximum.accumulate(cum_pnl)
    dd = cum_pnl - peak
    max_dd = float(dd.min())

    # Profit factor
    gross_wins = net_pnls[net_pnls > 0].sum()
    gross_losses = abs(net_pnls[net_pnls < 0].sum())
    pf = gross_wins / gross_losses if gross_losses > 0 else float('inf')

    # Per-side stats
    long_mask = directions > 0
    short_mask = directions < 0

    stop_count = sum(1 for e in exits if e == 'stop')
    time_count = sum(1 for e in exits if e == 'time')

    metrics = {
        'total_trades': len(all_trades),
        'total_days': len(all_day_results),
        'trades_per_day': round(np.mean(daily_trades), 1),
        'trades_per_day_std': round(np.std(daily_trades), 1),
        'win_rate': round(wr, 4),
        'avg_pnl_ticks': round(float(net_pnls.mean()), 3),
        'avg_pnl_dollars': round(float(net_pnls.mean() * TICK_VALUE), 2),
        'total_pnl_ticks': round(float(net_pnls.sum()), 1),
        'total_pnl_dollars': round(float(net_pnls.sum() * TICK_VALUE), 2),
        'daily_sharpe': round(daily_sharpe, 3),
        'profit_factor': round(pf, 3),
        'max_dd_ticks': round(max_dd, 1),
        'max_dd_dollars': round(max_dd * TICK_VALUE, 2),
        'avg_hold_seconds': round(float(holds.mean()), 1),
        'stop_pct': round(stop_count / len(all_trades), 3),
        'time_exit_pct': round(time_count / len(all_trades), 3),
        'avg_gross_pnl_ticks': round(float(gross_pnls.mean()), 3),
        'long_trades': int(long_mask.sum()),
        'short_trades': int(short_mask.sum()),
        'long_avg_pnl': round(float(net_pnls[long_mask].mean()), 3) if long_mask.any() else 0,
        'short_avg_pnl': round(float(net_pnls[short_mask].mean()), 3) if short_mask.any() else 0,
        'long_wr': round(float((net_pnls[long_mask] > 0).mean()), 4) if long_mask.any() else 0,
        'short_wr': round(float((net_pnls[short_mask] > 0).mean()), 4) if short_mask.any() else 0,
        'daily_pnl_mean': round(float(daily_pnl_arr.mean()), 2),
        'daily_pnl_std': round(float(daily_pnl_arr.std()), 2),
        'best_day_ticks': round(float(daily_pnl_arr.max()), 1),
        'worst_day_ticks': round(float(daily_pnl_arr.min()), 1),
        'cost_ticks_rt': COST_TICKS,
        'stop_ticks': STOP_TICKS,
        'exit_seconds': EXIT_BARS * 0.1,
    }
    return metrics


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # Load data
    train_days, test_days = load_all()

    # Step 1: Train MFE models
    logger.info("\n=== STEP 1: Vol-gate (MFE prediction) ===")
    model_up, model_down = train_mfe_models(train_days)

    # Verify on train (IC sanity check)
    X_train = np.vstack([d['X'] for d in train_days])
    mfe_up_train = np.concatenate([d['mfe_up'] for d in train_days])
    mfe_down_train = np.concatenate([d['mfe_down'] for d in train_days])
    pred_up_tr = model_up.predict(X_train)
    pred_down_tr = model_down.predict(X_train)
    ic_up_tr = spearmanr(pred_up_tr, mfe_up_train).correlation
    ic_down_tr = spearmanr(pred_down_tr, mfe_down_train).correlation
    logger.info(f"  Train IC: mfe_up={ic_up_tr:.4f}, mfe_down={ic_down_tr:.4f}")
    del X_train, mfe_up_train, mfe_down_train, pred_up_tr, pred_down_tr

    # Apply vol-gate to test days
    test_gate = apply_vol_gate(model_up, model_down, test_days)

    # Verify flagged counts per day
    logger.info("\n  Vol-gate per day:")
    flagged_counts = []
    for g in test_gate:
        flagged_counts.append(g['n_flagged'])
        logger.info(f"    {g['date']}: {g['n_flagged']:>5}/{g['n_total']:>5} flagged "
                    f"(threshold={g['threshold']:.2f} ticks)")

    avg_flagged = np.mean(flagged_counts)
    logger.info(f"\n  Avg flagged/day: {avg_flagged:.0f} (target: 1500-2000)")

    # Verify IC on test set
    X_test = np.vstack([d['X'] for d in test_days])
    mfe_up_test = np.concatenate([d['mfe_up'] for d in test_days])
    mfe_down_test = np.concatenate([d['mfe_down'] for d in test_days])
    pred_up_te = model_up.predict(X_test)
    pred_down_te = model_down.predict(X_test)
    ic_up_te = spearmanr(pred_up_te, mfe_up_test).correlation
    ic_down_te = spearmanr(pred_down_te, mfe_down_test).correlation
    logger.info(f"  Test IC: mfe_up={ic_up_te:.4f}, mfe_down={ic_down_te:.4f}")

    # Step 2: Backtest
    logger.info("\n=== STEP 2: Backtest (held-out, last 24 days) ===")
    logger.info(f"  Direction: placeholder = sign(pred_mfe_up - pred_mfe_down)")
    logger.info(f"  Exit: {EXIT_BARS * 0.1:.0f}s time or -{STOP_TICKS} tick stop")
    logger.info(f"  Cost: {COST_TICKS} ticks RT")
    logger.info(f"  Cooldown: {MIN_BARS_BETWEEN_TRADES * 0.1:.0f}s between trades")

    all_results = []
    for g in test_gate:
        dr = backtest_day(g)
        all_results.append(dr)
        n_trades = len(dr['trades'])
        if n_trades > 0:
            day_pnl = sum(t['net_pnl_ticks'] for t in dr['trades'])
            logger.info(f"    {dr['date']}: {n_trades:>3} trades, "
                        f"PnL={day_pnl:>+7.1f} ticks")
        else:
            logger.info(f"    {dr['date']}: 0 trades")

    # Compute metrics
    metrics = compute_metrics(all_results)

    logger.info(f"\n{'='*60}")
    logger.info("BACKTEST RESULTS")
    logger.info(f"{'='*60}")
    for k, v in metrics.items():
        logger.info(f"  {k:<25} {v}")

    # Save results
    save_data = {
        'config': {
            'vol_percentile': VOL_PERCENTILE,
            'cost_ticks': COST_TICKS,
            'stop_ticks': STOP_TICKS,
            'exit_bars': EXIT_BARS,
            'exit_seconds': EXIT_BARS * 0.1,
            'cooldown_bars': MIN_BARS_BETWEEN_TRADES,
            'n_holdout_days': N_HOLDOUT,
            'direction_signal': 'placeholder: sign(pred_mfe_up - pred_mfe_down)',
        },
        'vol_gate': {
            'train_ic_mfe_up': round(ic_up_tr, 4),
            'train_ic_mfe_down': round(ic_down_tr, 4),
            'test_ic_mfe_up': round(ic_up_te, 4),
            'test_ic_mfe_down': round(ic_down_te, 4),
            'avg_flagged_per_day': round(avg_flagged, 0),
            'per_day': [{'date': g['date'], 'flagged': g['n_flagged'],
                         'total': g['n_total'], 'threshold': round(g['threshold'], 2)}
                        for g in test_gate],
        },
        'backtest_metrics': metrics,
    }

    out_path = OUTPUT_DIR / 'vol_gate_backtest_results.json'
    with open(out_path, 'w') as f:
        json.dump(save_data, f, indent=2)
    logger.info(f"\nResults saved to {out_path}")

    # Save models
    model_up.save_model(str(OUTPUT_DIR / 'lgbm_mfe_up.txt'))
    model_down.save_model(str(OUTPUT_DIR / 'lgbm_mfe_down.txt'))
    logger.info(f"Models saved to {OUTPUT_DIR}")

    logger.info(f"\nTotal time: {time.time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
