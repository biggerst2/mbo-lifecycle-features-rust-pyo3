#!/usr/bin/env python3
"""
RL push-top detection — PPO agent for optimal fade entry timing.

Environment:
  - Trigger: vol-gate (top-10% MFE) + push ≥10 ticks in 60s
  - Episode = one push event. Agent observes state every 1s (10 bars).
  - State (8 features): ticks_moved, seconds_elapsed, aggr_flow_with,
    aggr_flow_against, spread_ratio, depth_ratio, depth_change_rate, vol_decay
  - Action: WAIT(0) or ENTER_FADE(1)
  - On ENTER_FADE: open fade position, simulate TP+15/SL-30/300s exit → reward = PnL - 1.5t
  - If never enters: reward = 0
  - Max episode length: 60s (60 timesteps at 1s)

Training: PPO, 100 days train, 24 val, 24 test (chronological)
Baseline: dumb 5s delay → WR=70%, PnL=+0.63t/trade
"""

import json
import logging
import time
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
import lightgbm as lgb

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
logger = logging.getLogger('rl_push')

PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
GATE_DIR = Path('output/vol_gate')
OUTPUT_DIR = Path('output/rl_push_top')
TICK_SIZE = 0.25
COST_TICKS = 1.5
TP_TICKS = 15
SL_TICKS = 30
EXIT_BARS = 3000  # 300s max
VOL_PERCENTILE = 90
PUSH_THRESHOLD = 10
PUSH_WINDOW_BARS = 600  # 60s
EPISODE_MAX_STEPS = 60  # 60s max wait
STEP_BARS = 10  # 1s per RL step
N_FEATURES = 8

# Data splits (chronological)
N_TRAIN = 100
N_VAL = 24
N_TEST = 24  # last 24 = held-out


# ─────────────────────────────────────────────────────────────────
# Push episode extraction
# ─────────────────────────────────────────────────────────────────
def detect_push(mid, bar_idx):
    """Detect push ending at bar_idx. Returns (push_dir, push_start_bar, peak_bar) or None."""
    ws = max(0, bar_idx - PUSH_WINDOW_BARS)
    if ws >= bar_idx or mid[bar_idx] <= 0:
        return None
    w = mid[ws:bar_idx + 1]
    if len(w) < 10:
        return None

    min_val, max_up, peak_up = w[0], 0.0, 0
    max_val, max_dn, trough_dn = w[0], 0.0, 0
    min_idx = 0

    for j in range(1, len(w)):
        if w[j] <= 0:
            continue
        up = (w[j] - min_val) / TICK_SIZE
        if up > max_up:
            max_up = up
            peak_up = j
        if w[j] < min_val:
            min_val = w[j]
            min_idx = j
        dn = (max_val - w[j]) / TICK_SIZE
        if dn > max_dn:
            max_dn = dn
            trough_dn = j
        if w[j] > max_val:
            max_val = w[j]

    if max_up >= PUSH_THRESHOLD and max_up >= max_dn:
        return (+1, ws + min_idx, ws + peak_up)
    elif max_dn >= PUSH_THRESHOLD:
        return (-1, ws, ws + trough_dn)
    return None


def compute_episode_features(mid, bid_px, ask_px, bid_sz, ask_sz, v3_feat,
                              push_start_bar, peak_bar, detect_bar, push_dir, n_mid):
    """Extract 8 features per second for the episode window after DETECTION.

    Episode window: detect_bar to detect_bar + EPISODE_MAX_STEPS * STEP_BARS
    All features are real-time observable at each step. No look-ahead.
    """
    states = []
    entry_prices = []
    entry_bars = []

    # Reference prices from push (known at detection time)
    m_peak = mid[peak_bar] if mid[peak_bar] > 0 else mid[detect_bar]
    spread_at_detect = (ask_px[detect_bar] - bid_px[detect_bar]) if ask_px[detect_bar] > 0 else TICK_SIZE

    # Pre-push depth on swept side (known at detection)
    if push_dir > 0:
        depth_pre = float(ask_sz[push_start_bar]) if ask_sz[push_start_bar] > 0 else 1.0
    else:
        depth_pre = float(bid_sz[push_start_bar]) if bid_sz[push_start_bar] > 0 else 1.0

    for step in range(EPISODE_MAX_STEPS):
        bar = detect_bar + step * STEP_BARS
        if bar >= n_mid or mid[bar] <= 0:
            break

        # 1. Ticks moved from peak (how far has price reverted from peak?)
        #    Positive = price still at/near peak, Negative = reverting
        ticks_from_peak = push_dir * (mid[bar] - m_peak) / TICK_SIZE

        # 2. Seconds since detection
        secs_since_detect = step  # each step is 1s

        # 3-4. Aggressive flow with/against push direction (real-time)
        feat_idx = min(bar, len(v3_feat) - 1)
        dofi_1s = float(v3_feat[feat_idx, 48]) if feat_idx < len(v3_feat) else 0
        flow_with = push_dir * dofi_1s
        flow_against = -flow_with

        # 5. Spread ratio vs detection
        spread_now = ask_px[bar] - bid_px[bar] if ask_px[bar] > 0 else TICK_SIZE
        spread_ratio = spread_now / max(spread_at_detect, TICK_SIZE * 0.5)

        # 6. Depth ratio (swept side now / pre-push)
        if push_dir > 0:
            depth_now = float(ask_sz[bar])
        else:
            depth_now = float(bid_sz[bar])
        depth_ratio = depth_now / max(depth_pre, 1.0)

        # 7. Depth change rate (swept side, 3s delta)
        bar_3s_ago = max(0, bar - 30)
        if push_dir > 0:
            depth_3s_ago = float(ask_sz[bar_3s_ago])
        else:
            depth_3s_ago = float(bid_sz[bar_3s_ago])
        depth_change = (depth_now - depth_3s_ago) / max(depth_pre, 1.0)

        # 8. Volume decay (short vs medium window)
        dofi_5s = float(v3_feat[feat_idx, 49]) if feat_idx < len(v3_feat) else 0
        vol_decay = abs(dofi_1s) / max(abs(dofi_5s), 0.01)

        state = np.array([
            ticks_from_peak,
            secs_since_detect / 60.0,  # normalize to [0, 1]
            flow_with,
            flow_against,
            spread_ratio,
            depth_ratio,
            depth_change,
            min(vol_decay, 5.0),
        ], dtype=np.float32)

        states.append(state)
        entry_bars.append(bar)
        entry_prices.append(float(mid[bar]))

    return states, entry_bars, entry_prices


def simulate_fade_trade(mid, entry_bar, entry_price, fade_dir, n_mid):
    """Simulate TP+15/SL-30/300s exit. Returns net PnL in ticks."""
    for dt in range(1, EXIT_BARS + 1):
        b = entry_bar + dt
        if b >= n_mid or mid[b] <= 0:
            continue
        pnl = fade_dir * (mid[b] - entry_price) / TICK_SIZE
        if pnl >= TP_TICKS:
            return pnl - COST_TICKS
        if pnl <= -SL_TICKS:
            return pnl - COST_TICKS
    # Timeout
    exit_bar = entry_bar + EXIT_BARS
    if exit_bar < n_mid and mid[exit_bar] > 0:
        return fade_dir * (mid[exit_bar] - entry_price) / TICK_SIZE - COST_TICKS
    return -COST_TICKS  # fallback


def extract_episodes(day_data_list):
    """Extract all push episodes from day data."""
    episodes = []
    for dd in day_data_list:
        mid = dd['mid']
        bid_px = dd['bid_px']
        ask_px = dd['ask_px']
        bid_sz = dd['bid_sz']
        ask_sz = dd['ask_sz']
        v3_feat = dd['v3_feat']
        hv_bars = dd['hv_bars']
        n_mid = len(mid)

        seen_detections = set()
        for hv_bar in hv_bars:
            hv_bar = int(hv_bar)
            push = detect_push(mid, hv_bar)
            if push is None:
                continue
            push_dir, push_start, peak_bar = push

            # Deduplicate: same detection zone within 300 bars
            detect_key = hv_bar // 300
            if detect_key in seen_detections:
                continue
            seen_detections.add(detect_key)

            # Episode starts at hv_bar (detection point), NOT peak_bar
            detect_bar = hv_bar
            if detect_bar + EPISODE_MAX_STEPS * STEP_BARS + EXIT_BARS >= n_mid:
                continue

            states, entry_bars, entry_prices = compute_episode_features(
                mid, bid_px, ask_px, bid_sz, ask_sz, v3_feat,
                push_start, peak_bar, detect_bar, push_dir, n_mid)

            if len(states) < 5:
                continue

            fade_dir = -push_dir

            # Pre-compute fade PnL for each possible entry point
            entry_pnls = []
            for eb, ep in zip(entry_bars, entry_prices):
                pnl = simulate_fade_trade(mid, eb, ep, fade_dir, n_mid)
                entry_pnls.append(pnl)

            episodes.append({
                'states': states,
                'entry_pnls': entry_pnls,
                'push_dir': push_dir,
                'date': dd['date'],
            })

    return episodes


# ─────────────────────────────────────────────────────────────────
# PPO Agent
# ─────────────────────────────────────────────────────────────────
class PolicyNet(nn.Module):
    def __init__(self, n_features=N_FEATURES, hidden=64):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(n_features, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
        )
        self.policy = nn.Linear(hidden, 2)  # WAIT, ENTER_FADE
        self.value = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.policy(h), self.value(h)

    def get_action(self, state, deterministic=False):
        logits, value = self.forward(state)
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            action = probs.argmax(dim=-1)
        else:
            dist = Categorical(probs)
            action = dist.sample()
        log_prob = F.log_softmax(logits, dim=-1).gather(-1, action.unsqueeze(-1)).squeeze(-1)
        return action, log_prob, value.squeeze(-1)


def run_episode(policy, episode, deterministic=False):
    """Run one episode, return trajectory."""
    states = episode['states']
    entry_pnls = episode['entry_pnls']
    T = len(states)

    traj_states = []
    traj_actions = []
    traj_log_probs = []
    traj_values = []
    entry_step = None
    reward = 0.0

    for t in range(T):
        state_t = torch.tensor(states[t], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad() if deterministic else torch.enable_grad():
            action, log_prob, value = policy.get_action(state_t, deterministic)

        traj_states.append(states[t])
        traj_actions.append(action.item())
        traj_log_probs.append(log_prob.item())
        traj_values.append(value.item())

        if action.item() == 1:  # ENTER_FADE
            entry_step = t
            reward = entry_pnls[t]
            break

    # If never entered, reward = 0
    if entry_step is None:
        reward = 0.0

    return {
        'states': traj_states,
        'actions': traj_actions,
        'log_probs': traj_log_probs,
        'values': traj_values,
        'reward': reward,
        'entered': entry_step is not None,
        'entry_step': entry_step,
    }


def ppo_update(policy, optimizer, batch, clip_eps=0.2, gamma=0.99, vf_coef=0.5, ent_coef=0.01):
    """PPO update on a batch of trajectories."""
    all_states = []
    all_actions = []
    all_old_log_probs = []
    all_returns = []
    all_advantages = []

    for traj in batch:
        T = len(traj['states'])
        if T == 0:
            continue
        reward = traj['reward']

        # Simple: reward at terminal step, 0 elsewhere
        returns = np.zeros(T, dtype=np.float32)
        returns[-1] = reward
        for t in range(T - 2, -1, -1):
            returns[t] = gamma * returns[t + 1]

        values = np.array(traj['values'], dtype=np.float32)
        advantages = returns - values

        all_states.extend(traj['states'])
        all_actions.extend(traj['actions'])
        all_old_log_probs.extend(traj['log_probs'])
        all_returns.extend(returns.tolist())
        all_advantages.extend(advantages.tolist())

    if not all_states:
        return 0.0

    states_t = torch.tensor(np.array(all_states), dtype=torch.float32)
    actions_t = torch.tensor(all_actions, dtype=torch.long)
    old_log_probs_t = torch.tensor(all_old_log_probs, dtype=torch.float32)
    returns_t = torch.tensor(all_returns, dtype=torch.float32)
    advantages_t = torch.tensor(all_advantages, dtype=torch.float32)

    # Normalize advantages
    if advantages_t.std() > 1e-8:
        advantages_t = (advantages_t - advantages_t.mean()) / (advantages_t.std() + 1e-8)

    logits, values = policy(states_t)
    log_probs = F.log_softmax(logits, dim=-1)
    new_log_probs = log_probs.gather(1, actions_t.unsqueeze(1)).squeeze(1)

    ratio = torch.exp(new_log_probs - old_log_probs_t)
    surr1 = ratio * advantages_t
    surr2 = torch.clamp(ratio, 1 - clip_eps, 1 + clip_eps) * advantages_t
    policy_loss = -torch.min(surr1, surr2).mean()

    value_loss = F.mse_loss(values.squeeze(), returns_t)

    entropy = -(F.softmax(logits, dim=-1) * log_probs).sum(dim=-1).mean()

    loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    optimizer.step()

    return loss.item()


def evaluate(policy, episodes, deterministic=True):
    """Evaluate policy on episodes. Return metrics."""
    results = []
    for ep in episodes:
        traj = run_episode(policy, ep, deterministic)
        results.append(traj)

    entered = [r for r in results if r['entered']]
    not_entered = [r for r in results if not r['entered']]

    if not entered:
        return {
            'n_episodes': len(results),
            'entry_rate': 0,
            'n_entered': 0,
            'avg_pnl': 0,
            'wr': 0,
            'avg_entry_step': 0,
        }

    pnls = np.array([r['reward'] for r in entered])
    entry_steps = np.array([r['entry_step'] for r in entered])

    return {
        'n_episodes': len(results),
        'entry_rate': round(len(entered) / len(results), 3),
        'n_entered': len(entered),
        'avg_pnl': round(float(pnls.mean()), 3),
        'wr': round(float((pnls > 0).mean()), 4),
        'total_pnl': round(float(pnls.sum()), 1),
        'avg_entry_step': round(float(entry_steps.mean()), 1),
        'avg_entry_s': round(float(entry_steps.mean()), 1),
        'median_pnl': round(float(np.median(pnls)), 3),
    }


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    torch.manual_seed(42)
    np.random.seed(42)

    # Load vol-gate models
    model_up = lgb.Booster(model_file=str(GATE_DIR / 'lgbm_mfe_up.txt'))
    model_down = lgb.Booster(model_file=str(GATE_DIR / 'lgbm_mfe_down.txt'))

    # Load all days
    files = sorted(PROC_DIR.glob('*.npz'))
    n_total = len(files)
    logger.info(f"Total files: {n_total}")

    all_days = []
    for fi, f in enumerate(files):
        d = np.load(f, allow_pickle=True)
        mid = d['mid'].astype(np.float64)
        pp = d['prediction_points'].astype(np.int64)
        X = d['v3_features_sampled'].astype(np.float32)
        v3_feat = d['v3_features_all'].astype(np.float32)

        valid = np.all(np.isfinite(X), axis=1)
        pred_total = model_up.predict(X[valid]) + model_down.predict(X[valid])
        threshold = np.percentile(pred_total, VOL_PERCENTILE)
        hv_bars = pp[valid][pred_total >= threshold]

        all_days.append({
            'date': f.stem,
            'mid': mid,
            'bid_px': d['bid_px'].astype(np.float64),
            'ask_px': d['ask_px'].astype(np.float64),
            'bid_sz': d['bid_sz'].astype(np.int32),
            'ask_sz': d['ask_sz'].astype(np.int32),
            'v3_feat': v3_feat,
            'hv_bars': hv_bars,
        })

        if (fi + 1) % 30 == 0:
            logger.info(f"  Loaded {fi+1}/{n_total}")

    logger.info(f"All days loaded in {time.time()-t_start:.0f}s")

    # Split chronologically
    train_days = all_days[:N_TRAIN]
    val_days = all_days[N_TRAIN:N_TRAIN + N_VAL]
    test_days = all_days[N_TRAIN + N_VAL:]

    logger.info(f"Train: {len(train_days)} days ({train_days[0]['date']}-{train_days[-1]['date']})")
    logger.info(f"Val:   {len(val_days)} days ({val_days[0]['date']}-{val_days[-1]['date']})")
    logger.info(f"Test:  {len(test_days)} days ({test_days[0]['date']}-{test_days[-1]['date']})")

    # Extract episodes
    logger.info("\nExtracting push episodes...")
    t0 = time.time()
    train_eps = extract_episodes(train_days)
    val_eps = extract_episodes(val_days)
    test_eps = extract_episodes(test_days)
    logger.info(f"  Train: {len(train_eps)} episodes")
    logger.info(f"  Val:   {len(val_eps)} episodes")
    logger.info(f"  Test:  {len(test_eps)} episodes")
    logger.info(f"  Extraction: {time.time()-t0:.0f}s")

    # Baseline: dumb 5s delay (step=5 in episode)
    logger.info("\n=== BASELINE: 5s delay ===")
    for label, eps in [('Train', train_eps), ('Val', val_eps), ('Test', test_eps)]:
        entered = 0
        pnls = []
        for ep in eps:
            step = 5  # 5s
            if step < len(ep['entry_pnls']):
                pnls.append(ep['entry_pnls'][step])
                entered += 1
        pnls = np.array(pnls) if pnls else np.array([0])
        logger.info(f"  {label}: {entered}/{len(eps)} entered, "
                     f"WR={float((pnls>0).mean())*100:.1f}%, "
                     f"AvgPnL={float(pnls.mean()):+.3f}t")

    # PPO Training
    logger.info("\n=== PPO TRAINING ===")
    policy = PolicyNet(N_FEATURES, hidden=64)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    BATCH_SIZE = 256
    MAX_STEPS = 200_000
    EVAL_EVERY = 5_000
    PATIENCE = 50_000

    best_val_pnl = -float('inf')
    best_val_step = 0
    best_state = None
    step = 0
    epoch = 0
    train_log = []

    while step < MAX_STEPS:
        epoch += 1
        # Shuffle training episodes
        perm = np.random.permutation(len(train_eps))

        for batch_start in range(0, len(train_eps), BATCH_SIZE):
            batch_idx = perm[batch_start:batch_start + BATCH_SIZE]
            batch_eps = [train_eps[i] for i in batch_idx]

            # Collect trajectories
            trajectories = []
            for ep in batch_eps:
                traj = run_episode(policy, ep, deterministic=False)
                trajectories.append(traj)

            # PPO update
            loss = ppo_update(policy, optimizer, trajectories)
            step += len(batch_eps)

            # Evaluate
            if step % EVAL_EVERY < BATCH_SIZE or step >= MAX_STEPS:
                val_metrics = evaluate(policy, val_eps)
                train_sample = evaluate(policy, train_eps[:500])

                entry = {
                    'step': step,
                    'epoch': epoch,
                    'loss': round(loss, 4),
                    'train_wr': train_sample['wr'],
                    'train_pnl': train_sample['avg_pnl'],
                    'train_entry_rate': train_sample['entry_rate'],
                    'val_wr': val_metrics['wr'],
                    'val_pnl': val_metrics['avg_pnl'],
                    'val_entry_rate': val_metrics['entry_rate'],
                    'val_entry_s': val_metrics['avg_entry_s'],
                }
                train_log.append(entry)

                logger.info(f"  Step {step:>6}: loss={loss:.4f} | "
                             f"Train WR={train_sample['wr']*100:.1f}% PnL={train_sample['avg_pnl']:+.2f}t "
                             f"ent={train_sample['entry_rate']:.2f} | "
                             f"Val WR={val_metrics['wr']*100:.1f}% PnL={val_metrics['avg_pnl']:+.2f}t "
                             f"ent={val_metrics['entry_rate']:.2f} @{val_metrics['avg_entry_s']:.0f}s")

                # Best checkpoint
                if val_metrics['avg_pnl'] > best_val_pnl and val_metrics['entry_rate'] > 0.1:
                    best_val_pnl = val_metrics['avg_pnl']
                    best_val_step = step
                    best_state = {k: v.clone() for k, v in policy.state_dict().items()}
                    torch.save(best_state, OUTPUT_DIR / 'ppo_push_top_best.pt')

                # Early stop
                if step - best_val_step > PATIENCE and best_state is not None:
                    logger.info(f"  Early stop: no improvement for {PATIENCE} steps")
                    break

        if step - best_val_step > PATIENCE and best_state is not None:
            break

    # Load best and evaluate on test
    logger.info(f"\n=== FINAL EVALUATION (best step={best_val_step}) ===")
    if best_state is not None:
        policy.load_state_dict(best_state)

    for label, eps in [('Train', train_eps), ('Val', val_eps), ('Test', test_eps)]:
        m = evaluate(policy, eps)
        logger.info(f"  {label}: {m['n_entered']}/{m['n_episodes']} entered ({m['entry_rate']*100:.0f}%), "
                     f"WR={m['wr']*100:.1f}%, AvgPnL={m['avg_pnl']:+.3f}t, "
                     f"TotalPnL={m.get('total_pnl',0):.0f}t, Entry@{m['avg_entry_s']:.0f}s")

    # Baseline comparison
    logger.info("\n=== COMPARISON ===")
    logger.info(f"  {'Method':<20} {'WR':>6} {'AvgPnL':>8} {'Entry%':>7}")
    logger.info(f"  {'-'*45}")

    # Test baseline
    bl_pnls = []
    for ep in test_eps:
        if 5 < len(ep['entry_pnls']):
            bl_pnls.append(ep['entry_pnls'][5])
    bl_pnls = np.array(bl_pnls) if bl_pnls else np.array([0])
    bl_wr = float((bl_pnls > 0).mean())
    bl_avg = float(bl_pnls.mean())

    test_m = evaluate(policy, test_eps)
    logger.info(f"  {'Baseline (5s delay)':<20} {bl_wr*100:>5.1f}% {bl_avg:>+8.3f}t {'100.0':>6}%")
    logger.info(f"  {'RL PPO':<20} {test_m['wr']*100:>5.1f}% {test_m['avg_pnl']:>+8.3f}t "
                 f"{test_m['entry_rate']*100:>5.1f}%")

    # Save results
    results = {
        'config': {
            'n_features': N_FEATURES,
            'tp_ticks': TP_TICKS, 'sl_ticks': SL_TICKS,
            'push_threshold': PUSH_THRESHOLD,
            'max_steps': MAX_STEPS, 'patience': PATIENCE,
            'lr': 3e-4, 'batch_size': BATCH_SIZE,
        },
        'episodes': {
            'train': len(train_eps), 'val': len(val_eps), 'test': len(test_eps),
        },
        'baseline_test': {
            'wr': round(bl_wr, 4), 'avg_pnl': round(bl_avg, 3),
        },
        'rl_test': {
            'wr': test_m['wr'], 'avg_pnl': test_m['avg_pnl'],
            'entry_rate': test_m['entry_rate'],
            'n_entered': test_m['n_entered'],
            'avg_entry_s': test_m['avg_entry_s'],
        },
        'best_val_step': best_val_step,
        'best_val_pnl': round(best_val_pnl, 3),
        'train_log': train_log,
    }
    with open(OUTPUT_DIR / 'rl_push_top_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    logger.info(f"\nSaved to {OUTPUT_DIR}")
    logger.info(f"Total time: {time.time()-t_start:.0f}s")


if __name__ == '__main__':
    main()
