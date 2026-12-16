"""
Fix label noise: recompute fwd_ret as pure mid-to-mid,
rerun CPCV baseline and selective trading with clean labels.
"""

import json
import logging
import sys
import time
from pathlib import Path
from itertools import combinations

import numpy as np
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1].parent / 'nq_ts_rl_work'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('clean_labels')

PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
OUTPUT_DIR = Path('output')
TICK_SIZE = 0.25
FIXED_BARS = 3000  # 300s at 100ms


def load_and_clean():
    """Load data, recompute fwd_ret as pure mid[pp+3000]-mid[pp]/0.25."""
    files = sorted(PROC_DIR.glob('*.npz'))
    all_feats = []
    all_fwd_clean = []
    all_fwd_stored = []
    n_days = 0

    for f in files:
        d = np.load(f, allow_pickle=True)
        pp = d['prediction_points']
        feats = d['v3_features_sampled']
        fwd_stored = d['fwd_ret_ticks_5min']
        mid = d['mid']
        if len(pp) == 0:
            continue

        # Clean forward return: pure mid-to-mid
        fwd_clean = np.full(len(pp), np.nan)
        for i in range(len(pp)):
            entry_bar = pp[i]
            exit_bar = entry_bar + FIXED_BARS
            if exit_bar < len(mid) and mid[entry_bar] > 0 and mid[exit_bar] > 0:
                fwd_clean[i] = (mid[exit_bar] - mid[entry_bar]) / TICK_SIZE

        all_feats.append(feats)
        all_fwd_clean.append(fwd_clean)
        all_fwd_stored.append(fwd_stored)
        n_days += 1

    features = np.concatenate(all_feats)
    fwd_clean = np.concatenate(all_fwd_clean)
    fwd_stored = np.concatenate(all_fwd_stored)
    logger.info(f"Loaded {len(features):,} samples, {n_days} days")
    return features, fwd_clean, fwd_stored


def compare_labels(fwd_clean, fwd_stored):
    """Compare clean vs stored forward returns."""
    logger.info("\n=== 1. LABEL COMPARISON: clean vs stored ===")

    both_valid = ~np.isnan(fwd_clean) & ~np.isnan(fwd_stored)
    c = fwd_clean[both_valid]
    s = fwd_stored[both_valid]

    diff = s - c
    logger.info(f"  N valid: {both_valid.sum():,}")
    logger.info(f"  Mean abs diff: {np.mean(np.abs(diff)):.4f} ticks")
    logger.info(f"  Median abs diff: {np.median(np.abs(diff)):.4f} ticks")
    logger.info(f"  Std diff: {np.std(diff):.4f} ticks")
    logger.info(f"  Max abs diff: {np.max(np.abs(diff)):.4f} ticks")

    # Sign disagreement
    sign_c = np.sign(c)
    sign_s = np.sign(s)
    disagree = (sign_c != sign_s) & (sign_c != 0) & (sign_s != 0)
    logger.info(f"  Sign disagreement: {disagree.sum():,} / {both_valid.sum():,} = {disagree.mean()*100:.1f}%")

    # Where do they disagree? Small moves
    dis_c = np.abs(c[disagree])
    dis_s = np.abs(s[disagree])
    logger.info(f"  In disagreements:")
    logger.info(f"    Mean abs(clean): {np.mean(dis_c):.2f} ticks")
    logger.info(f"    Mean abs(stored): {np.mean(dis_s):.2f} ticks")
    logger.info(f"    Median abs(clean): {np.median(dis_c):.2f} ticks")

    # Distribution of clean
    logger.info(f"\n  Clean fwd_ret distribution:")
    logger.info(f"    Mean:   {np.mean(c):.4f}")
    logger.info(f"    Std:    {np.std(c):.4f}")
    logger.info(f"    Median: {np.median(c):.4f}")
    logger.info(f"    abs mean: {np.mean(np.abs(c)):.2f}")
    logger.info(f"    abs median: {np.median(np.abs(c)):.2f}")

    return {
        'n_valid': int(both_valid.sum()),
        'mean_abs_diff': round(float(np.mean(np.abs(diff))), 4),
        'median_abs_diff': round(float(np.median(np.abs(diff))), 4),
        'std_diff': round(float(np.std(diff)), 4),
        'sign_disagreement_pct': round(float(disagree.mean() * 100), 2),
    }


def cpcv_splits(n, n_groups=5, n_test=2, embargo=500):
    gs = n // n_groups
    groups = [np.arange(i * gs, min((i + 1) * gs, n)) for i in range(n_groups)]
    splits = []
    for tg in combinations(range(n_groups), n_test):
        test_idx = np.concatenate([groups[g] for g in tg])
        train_idx = np.concatenate([groups[g] for g in range(n_groups) if g not in tg])
        test_set = set(test_idx.tolist())
        st = np.sort(test_idx)
        brk = np.where(np.diff(st) > 1)[0]
        bs = [st[0]] + [st[b + 1] for b in brk]
        be = [st[b] for b in brk] + [st[-1]]
        excl = set()
        for s, e in zip(bs, be):
            excl.update(range(max(0, s - embargo), min(n, e + embargo + 1)))
        train_idx = np.array([i for i in train_idx if i not in test_set and i not in excl])
        splits.append((train_idx, test_idx))
    return splits


def run_cpcv_baseline(features, fwd_clean):
    """CPCV baseline with clean labels. Same config as original."""
    logger.info("\n=== 2. CPCV BASELINE WITH CLEAN LABELS ===")

    valid = ~np.isnan(fwd_clean)
    X = np.nan_to_num(features[valid], nan=0.0)
    y = fwd_clean[valid]
    n = len(X)

    # Quintile targets from clean returns
    q = np.nanpercentile(y, [20, 40, 60, 80])

    splits = cpcv_splits(n)
    logger.info(f"  {len(splits)} CPCV folds, {n:,} samples")

    oof_scores = np.full(n, np.nan)
    fold_ics = []

    for fi, (tr, te) in enumerate(splits):
        q_tr = np.nanpercentile(y[tr], [20, 40, 60, 80])
        target_tr = np.digitize(y[tr], q_tr)
        target_te = np.digitize(y[te], q_tr)

        params = {'objective': 'multiclass', 'num_class': 5, 'metric': 'multi_logloss',
                  'num_leaves': 31, 'learning_rate': 0.05, 'n_estimators': 150,
                  'min_child_samples': 50, 'subsample': 0.8, 'colsample_bytree': 0.8,
                  'reg_alpha': 0.1, 'reg_lambda': 1.0, 'verbose': -1, 'seed': 42}
        m = lgb.LGBMClassifier(**params)
        m.fit(X[tr], target_tr, eval_set=[(X[te], target_te)],
              callbacks=[lgb.early_stopping(30, verbose=False)])
        proba = m.predict_proba(X[te])
        score = proba[:, 4] - proba[:, 0]

        # IC on this fold
        fold_ic = np.corrcoef(score, y[te])[0, 1]
        fold_ics.append(fold_ic)

        for i, idx in enumerate(te):
            if np.isnan(oof_scores[idx]):
                oof_scores[idx] = score[i]

        logger.info(f"  Fold {fi+1}/{len(splits)}: IC={fold_ic:.4f}")

    # Overall IC
    oof_valid = ~np.isnan(oof_scores)
    overall_ic = np.corrcoef(oof_scores[oof_valid], y[oof_valid])[0, 1]
    ic_arr = np.array(fold_ics)
    t_stat = np.mean(ic_arr) / (np.std(ic_arr) / np.sqrt(len(ic_arr)))

    # Direction accuracy
    pred_dir = np.sign(oof_scores[oof_valid])
    actual_dir = np.sign(y[oof_valid])
    wr = ((pred_dir == actual_dir) & (pred_dir != 0)).sum() / (pred_dir != 0).sum()

    logger.info(f"\n  CPCV Results (clean labels):")
    logger.info(f"    IC mean:  {np.mean(ic_arr):.4f}")
    logger.info(f"    IC std:   {np.std(ic_arr):.4f}")
    logger.info(f"    t-stat:   {t_stat:.2f}")
    logger.info(f"    Overall IC: {overall_ic:.4f}")
    logger.info(f"    Direction WR: {wr*100:.1f}%")
    logger.info(f"    Per-fold IC: {[round(x, 4) for x in fold_ics]}")

    return oof_scores, y, oof_valid, {
        'ic_mean': round(float(np.mean(ic_arr)), 4),
        'ic_std': round(float(np.std(ic_arr)), 4),
        't_stat': round(float(t_stat), 2),
        'overall_ic': round(float(overall_ic), 4),
        'direction_wr': round(float(wr), 4),
        'fold_ics': [round(float(x), 4) for x in fold_ics],
        'n_samples': int(n),
        'n_folds': len(splits),
    }


def run_selective(oof_scores, y_clean, oof_valid):
    """Selective trading with isotonic calibration on clean labels."""
    logger.info("\n=== 3. SELECTIVE TRADING WITH CLEAN LABELS ===")

    raw = oof_scores[oof_valid]
    rets = y_clean[oof_valid]
    binary = (rets > 0).astype(np.float64)

    # Isotonic calibration
    iso = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds='clip')
    iso.fit(raw, binary)
    cal = iso.predict(raw)

    thresholds = [0.55, 0.60, 0.62, 0.65, 0.70]
    results = {}

    for th in thresholds:
        long_mask = cal >= th
        short_mask = cal <= (1.0 - th)
        sel = long_mask | short_mask

        if sel.sum() < 10:
            results[f'{th:.2f}'] = {'n': 0}
            continue

        dirs = np.where(cal[sel] >= 0.5, 1, -1)
        sel_rets = rets[sel]
        signed = dirs * sel_rets

        n_long = long_mask[sel].sum()
        n_short = short_mask[sel].sum()
        n_total = len(signed)
        pct_long = n_long / n_total * 100
        pct_short = n_short / n_total * 100

        ic = np.corrcoef(cal[sel], sel_rets)[0, 1] if n_total > 10 else 0
        wr = (signed > 0).mean()
        mean_pnl = np.mean(signed)

        # WR based on actual sim PnL (direction * clean_ret > 0)
        wr_gross = (signed > 0).mean()
        wr_net = (signed - 3.0 > 0).mean()

        results[f'{th:.2f}'] = {
            'n': int(n_total),
            'n_long': int(n_long),
            'n_short': int(n_short),
            'pct_long': round(float(pct_long), 1),
            'pct_short': round(float(pct_short), 1),
            'ic': round(float(ic), 4),
            'wr_gross': round(float(wr_gross), 4),
            'wr_net': round(float(wr_net), 4),
            'mean_signed_pnl': round(float(mean_pnl), 2),
        }

        logger.info(
            f"  {th:.2f}: n={n_total:>7,} L={n_long:>6,}({pct_long:4.1f}%) "
            f"S={n_short:>6,}({pct_short:4.1f}%) IC={ic:.4f} "
            f"WR_gross={wr_gross*100:.1f}% WR_net={wr_net*100:.1f}% "
            f"PnL={mean_pnl:.2f}"
        )

    return results


def main():
    t0 = time.time()

    features, fwd_clean, fwd_stored = load_and_clean()

    # 1. Compare labels
    comp = compare_labels(fwd_clean, fwd_stored)

    # 2. CPCV baseline with clean labels
    oof_scores, y_clean, oof_valid, cpcv_res = run_cpcv_baseline(features, fwd_clean)

    # 3. Selective trading
    sel_res = run_selective(oof_scores, y_clean, oof_valid)

    results = {
        'label_comparison': comp,
        'cpcv_baseline_clean': cpcv_res,
        'selective_clean': sel_res,
        'total_s': round(time.time() - t0, 1),
    }

    with open(OUTPUT_DIR / 'clean_labels_results.json', 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n{'=' * 70}")
    print(f"  CLEAN LABELS RERUN")
    print(f"{'=' * 70}")
    print(f"\n  1. Label comparison:")
    print(f"     Mean abs diff: {comp['mean_abs_diff']} ticks")
    print(f"     Sign disagreement: {comp['sign_disagreement_pct']}%")
    print(f"\n  2. CPCV Baseline (clean labels):")
    print(f"     IC: {cpcv_res['ic_mean']} ± {cpcv_res['ic_std']}")
    print(f"     t-stat: {cpcv_res['t_stat']}")
    print(f"     Direction WR: {cpcv_res['direction_wr']*100:.1f}%")
    print(f"     Per-fold: {cpcv_res['fold_ics']}")
    print(f"\n  3. Selective Trading (clean labels):")
    print(f"     {'Thresh':>7s} {'N':>8s} {'%Long':>6s} {'%Short':>7s} {'IC':>7s} "
          f"{'WR_gr':>6s} {'WR_net':>7s} {'PnL':>7s}")
    for k, v in sel_res.items():
        if v.get('n', 0) > 0:
            print(f"     {k:>7s} {v['n']:>8,} {v['pct_long']:>5.1f}% {v['pct_short']:>6.1f}% "
                  f"{v['ic']:>7.4f} {v['wr_gross']*100:>5.1f}% {v['wr_net']*100:>6.1f}% "
                  f"{v['mean_signed_pnl']:>7.2f}")
    print(f"\n  Done in {time.time() - t0:.0f}s")


if __name__ == '__main__':
    main()
