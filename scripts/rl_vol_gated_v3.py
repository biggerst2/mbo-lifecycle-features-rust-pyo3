"""
RL Experiment v3: Simplified — single env, manual training loop.
Avoids memory explosion from 4 envs × 100 days of precomputed data.
Each epoch: iterate through train days sequentially.
"""
import sys
import time
import json
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import torch
torch.set_num_threads(1)
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

BINS_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
TICK_SIZE = 0.25
N_FEATURES = 20
LOOKBACK = 600
MAX_HOLD = 3000
HARD_STOP = -15.0
VOL_GATE = 20.0
RT_COST = 3.0

# PPO hyperparams
LR = 3e-4
GAMMA = 0.99
CLIP = 0.2
BATCH_SIZE = 256
N_EPOCHS_PPO = 10  # PPO epochs per rollout
GAE_LAMBDA = 0.95
ROLLOUT_LEN = 4096  # steps per rollout before update
MAX_TOTAL_STEPS = 500_000
EVAL_EVERY = 50_000
PATIENCE = 100_000


def load_day_fast(proc_file, bins_file):
    """Load one day: bins summary + mid + pred_mfe. All vectorized."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d

    d = np.load(proc_file, allow_pickle=True)
    mid = d['mid'].astype(np.float64)

    if bins_file is not None and bins_file.exists():
        bins = np.load(bins_file).astype(np.float32)
    else:
        bins = np.zeros((len(mid), N_FEATURES), dtype=np.float32)

    min_len = min(len(mid), len(bins))
    mid = mid[:min_len]
    bins = bins[:min_len]
    T, F = bins.shape
    W = LOOKBACK

    # Summary features via cumsum (vectorized)
    cs = np.cumsum(bins, axis=0)
    cs2 = np.cumsum(bins ** 2, axis=0)
    n_valid = T - W

    if n_valid <= 0:
        return None

    roll_mean = (cs[W:] - cs[:-W]) / W
    roll_var = (cs2[W:] - cs2[:-W]) / W - roll_mean ** 2
    roll_std = np.sqrt(np.maximum(roll_var, 0))
    roll_last = bins[W-1:-1]

    cs_last100 = cs[W:W+n_valid] - cs[W-100:W-100+n_valid]
    cs_first100 = cs[100:100+n_valid] - cs[0:n_valid]
    roll_trend = (cs_last100 - cs_first100) / 100.0

    n = min(n_valid, len(roll_mean), len(roll_trend), len(roll_last))
    summary = np.zeros((T, F * 4), dtype=np.float32)
    summary[W:W+n, :F] = roll_mean[:n]
    summary[W:W+n, F:2*F] = roll_std[:n]
    summary[W:W+n, 2*F:3*F] = roll_last[:n]
    summary[W:W+n, 3*F:4*F] = roll_trend[:n]

    # Pred MFE
    m = mid.copy()
    m[m <= 0] = np.nan
    roll_max = maximum_filter1d(m, size=601, origin=300)
    roll_min = minimum_filter1d(m, size=601, origin=300)
    pred_mfe = np.where(np.isnan(roll_max) | np.isnan(roll_min), 0,
                        (roll_max - roll_min) / TICK_SIZE).astype(np.float32)
    pred_mfe[:W] = 0

    # Normalize summary per-day
    valid_slice = summary[W:W+1000]
    s_mean = valid_slice.mean(axis=0)
    s_std = valid_slice.std(axis=0)
    s_std = np.where(s_std < 1e-8, 1.0, s_std)
    summary = (summary - s_mean) / s_std

    return {
        'summary': summary,  # (T, 80) normalized
        'mid': mid,
        'pred_mfe': pred_mfe,
        'T': T,
        'date': str(d['date']) if 'date' in d else proc_file.stem,
    }


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim=84, n_actions=3):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(),
        )
        self.policy = nn.Linear(128, n_actions)
        self.value = nn.Linear(128, 1)

    def forward(self, x):
        h = self.shared(x)
        return self.policy(h), self.value(h).squeeze(-1)

    @torch.no_grad()
    def get_action(self, obs_np):
        obs = torch.from_numpy(obs_np).float().unsqueeze(0)
        logits, val = self(obs)
        dist = Categorical(logits=logits)
        action = dist.sample()
        return action.item(), dist.log_prob(action).item(), val.item()


class DaySimulator:
    """Simulate trading on a single day."""
    def __init__(self, day_data):
        self.d = day_data
        self.reset()

    def reset(self):
        self.t = LOOKBACK
        self.position = 0
        self.entry_price = 0.0
        self.hold_time = 0
        self.trades = []

    def get_obs(self):
        s = self.d['summary'][self.t].copy()  # (80,)
        pred_mfe_norm = self.d['pred_mfe'][self.t] / 50.0
        pos_feat = float(self.position)
        hold_feat = self.hold_time / MAX_HOLD
        unrealized = 0.0
        if self.position != 0 and self.d['mid'][self.t] > 0 and self.entry_price > 0:
            unrealized = self.position * (self.d['mid'][self.t] - self.entry_price) / TICK_SIZE / 20.0
        extra = np.array([pred_mfe_norm, pos_feat, hold_feat, unrealized], dtype=np.float32)
        return np.concatenate([s, extra])

    def step(self, action):
        reward = 0.0
        mid_t = self.d['mid'][self.t]
        can_open = self.d['pred_mfe'][self.t] > VOL_GATE

        if self.position == 0:
            if action == 1 and can_open:
                self.position = 1
                self.entry_price = mid_t
                self.hold_time = 0
            elif action == 2 and can_open:
                self.position = -1
                self.entry_price = mid_t
                self.hold_time = 0
        else:
            self.hold_time += 1
            unrealized = self.position * (mid_t - self.entry_price) / TICK_SIZE

            force_exit = (action == 0) or (self.hold_time >= MAX_HOLD) or (unrealized <= HARD_STOP)
            if force_exit:
                reward = unrealized - RT_COST
                self.trades.append({
                    'entry_t': self.t - self.hold_time, 'exit_t': self.t,
                    'direction': self.position,
                    'gross_pnl': float(unrealized), 'net_pnl': float(reward),
                    'hold_bars': self.hold_time,
                })
                self.position = 0
                self.entry_price = 0.0
                self.hold_time = 0

        self.t += 1
        done = self.t >= self.d['T'] - 1

        if done and self.position != 0:
            unrealized = self.position * (self.d['mid'][self.t-1] - self.entry_price) / TICK_SIZE
            reward += unrealized - RT_COST

        return reward, done


def collect_rollout(policy, day_data_list, day_idx_ref, rollout_len):
    """Collect rollout_len steps across multiple days."""
    obs_buf = []
    act_buf = []
    logp_buf = []
    rew_buf = []
    val_buf = []
    done_buf = []

    # Continue from where we left off
    di = day_idx_ref[0] % len(day_data_list)
    sim = DaySimulator(day_data_list[di])

    for _ in range(rollout_len):
        obs = sim.get_obs()
        action, logp, val = policy.get_action(obs)
        reward, done = sim.step(action)

        obs_buf.append(obs)
        act_buf.append(action)
        logp_buf.append(logp)
        rew_buf.append(reward)
        val_buf.append(val)
        done_buf.append(done)

        if done:
            di = (di + 1) % len(day_data_list)
            day_idx_ref[0] = di
            sim = DaySimulator(day_data_list[di])

    # Bootstrap value for last step
    with torch.no_grad():
        last_obs = torch.FloatTensor(sim.get_obs()).unsqueeze(0)
        _, last_val = policy(last_obs)
        last_val = last_val.item()

    # Compute GAE
    obs_t = torch.FloatTensor(np.array(obs_buf))
    act_t = torch.LongTensor(act_buf)
    logp_t = torch.FloatTensor(logp_buf)

    rewards = np.array(rew_buf)
    values = np.array(val_buf)
    dones = np.array(done_buf, dtype=np.float32)

    advantages = np.zeros(rollout_len)
    gae = 0.0
    for t in reversed(range(rollout_len)):
        if t == rollout_len - 1:
            next_val = last_val
        else:
            next_val = values[t + 1]
        delta = rewards[t] + GAMMA * next_val * (1 - dones[t]) - values[t]
        gae = delta + GAMMA * GAE_LAMBDA * (1 - dones[t]) * gae
        advantages[t] = gae

    returns = advantages + values
    adv_t = torch.FloatTensor(advantages)
    ret_t = torch.FloatTensor(returns)

    # Normalize advantages
    adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

    return obs_t, act_t, logp_t, adv_t, ret_t


def ppo_update(policy, optimizer, obs, act, old_logp, adv, ret):
    """PPO clipped objective update."""
    n = len(obs)
    total_loss = 0
    n_batches = 0

    for _ in range(N_EPOCHS_PPO):
        indices = torch.randperm(n)
        for start in range(0, n, BATCH_SIZE):
            end = min(start + BATCH_SIZE, n)
            idx = indices[start:end]

            logits, values = policy(obs[idx])
            dist = Categorical(logits=logits)
            new_logp = dist.log_prob(act[idx])

            ratio = torch.exp(new_logp - old_logp[idx])
            clipped = torch.clamp(ratio, 1 - CLIP, 1 + CLIP)
            policy_loss = -torch.min(ratio * adv[idx], clipped * adv[idx]).mean()

            value_loss = 0.5 * (values - ret[idx]).pow(2).mean()
            entropy = dist.entropy().mean()

            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

    return total_loss / max(n_batches, 1)


def evaluate_split(policy, day_data_list, split_name, max_bars_per_day=60000):
    """Evaluate policy on each day (truncated to max_bars_per_day for speed)."""
    daily_pnl = []
    all_trades = []

    for di, dd in enumerate(day_data_list):
        sim = DaySimulator(dd)
        done = False
        day_reward = 0.0
        steps = 0

        while not done and steps < max_bars_per_day:
            obs = sim.get_obs()
            action, _, _ = policy.get_action(obs)
            reward, done = sim.step(action)
            day_reward += reward
            steps += 1
        # Force close at truncation
        if not done and sim.position != 0 and sim.d['mid'][sim.t-1] > 0:
            unrealized = sim.position * (sim.d['mid'][sim.t-1] - sim.entry_price) / TICK_SIZE
            day_reward += unrealized - RT_COST

        for tr in sim.trades:
            tr['date'] = dd.get('date', f'day_{di}')
        all_trades.extend(sim.trades)
        daily_pnl.append(day_reward)

    n_days = len(day_data_list)
    n_trades = len(all_trades)
    tpd = n_trades / max(n_days, 1)

    if n_trades > 0:
        pnls = np.array([t['net_pnl'] for t in all_trades])
        mean_rew = float(pnls.mean())
        wr = float((pnls > 0).mean())
        mean_hold = float(np.mean([t['hold_bars'] for t in all_trades])) * 0.1
    else:
        mean_rew, wr, mean_hold = 0.0, 0.0, 0.0

    dp = np.array(daily_pnl)
    sharpe = float(dp.mean() / dp.std() * np.sqrt(252)) if dp.std() > 0 else 0.0

    cum = np.cumsum(dp)
    max_dd = 0.0
    peak = -np.inf
    for v in cum:
        if v > peak: peak = v
        dd = peak - v
        if dd > max_dd: max_dd = dd

    print(f"\n  {split_name} ({n_days} days, {n_trades} trades):")
    print(f"    Reward/trade: {mean_rew:.2f}  Trades/day: {tpd:.1f}  WR: {wr:.1%}")
    print(f"    Hold: {mean_hold:.1f}s  Sharpe: {sharpe:.2f}  MaxDD: {max_dd:.1f}  Total: {dp.sum():.1f}")

    si = np.argsort(dp)
    bot3 = ', '.join(str(day_data_list[i]['date']) + '=' + f'{dp[i]:.1f}' for i in si[:3])
    top3 = ', '.join(str(day_data_list[i]['date']) + '=' + f'{dp[i]:.1f}' for i in si[-3:])
    print(f"    Bottom 3: {bot3}")
    print(f"    Top 3:    {top3}")

    return {
        'mean_reward': round(mean_rew, 2), 'trades_per_day': round(tpd, 1),
        'win_rate': round(wr, 4), 'mean_hold_s': round(mean_hold, 1),
        'sharpe': round(sharpe, 2), 'max_dd': round(float(max_dd), 1),
        'total_pnl': round(float(dp.sum()), 1), 'n_trades': n_trades,
        'daily_pnl': [round(float(x), 1) for x in dp],
    }


def main():
    t0 = time.time()
    proc_files = sorted(PROC_DIR.glob('*.npz'))
    bins_files = sorted(BINS_DIR.glob('mamba_bins_*.npy'))
    bins_map = {bf.stem.replace('mamba_bins_', ''): bf for bf in bins_files}

    print(f"Total days: {len(proc_files)}")
    train_files = proc_files[:100]
    val_files = proc_files[101:125]
    test_files = proc_files[126:]
    print(f"Train: {len(train_files)}  Val: {len(val_files)}  Test: {len(test_files)}")

    # Load data — one day at a time, keep in list
    print("\nLoading data...")
    def load_files(files, name):
        data = []
        for i, pf in enumerate(files):
            bf = bins_map.get(pf.stem)
            dd = load_day_fast(pf, bf)
            if dd is not None:
                data.append(dd)
            if (i+1) % 25 == 0:
                print(f"  {name}: {i+1}/{len(files)}")
        print(f"  {name}: {len(data)} days")
        return data

    train_data = load_files(train_files, "train")
    val_data = load_files(val_files, "val")
    test_data = load_files(test_files, "test")

    gate_pcts = [float((d['pred_mfe'][LOOKBACK:] > VOL_GATE).mean()) for d in train_data]
    print(f"\nVol gate pass rate: {np.mean(gate_pcts):.1%}")
    print(f"Load time: {time.time()-t0:.0f}s")

    # Init policy
    obs_dim = N_FEATURES * 4 + 4  # 84
    policy = PolicyNetwork(obs_dim, 3)
    optimizer = optim.Adam(policy.parameters(), lr=LR)

    best_val_reward = -np.inf
    best_step = 0
    best_state = None
    total_steps = 0
    day_idx_ref = [0]

    print(f"\nTraining PPO (max {MAX_TOTAL_STEPS:,} steps, eval every {EVAL_EVERY:,})...")
    train_t0 = time.time()

    while total_steps < MAX_TOTAL_STEPS:
        # Collect rollout
        obs, act, logp, adv, ret = collect_rollout(policy, train_data, day_idx_ref, ROLLOUT_LEN)
        total_steps += ROLLOUT_LEN

        # PPO update
        loss = ppo_update(policy, optimizer, obs, act, logp, adv, ret)

        # Eval
        if total_steps % EVAL_EVERY < ROLLOUT_LEN:
            # Quick eval on 3 val days, max 30K bars each
            val_rewards = []
            for dd in val_data[:3]:
                sim = DaySimulator(dd)
                done = False
                r = 0
                max_eval_bars = 30000
                steps = 0
                while not done and steps < max_eval_bars:
                    obs_e = sim.get_obs()
                    a, _, _ = policy.get_action(obs_e)
                    rew, done = sim.step(a)
                    r += rew
                    steps += 1
                val_rewards.append(r)

            mean_val = np.mean(val_rewards)
            print(f"  [{total_steps:>7,}] loss={loss:.4f}  val_reward={mean_val:.1f}  "
                  f"({time.time()-train_t0:.0f}s)", flush=True)

            if mean_val > best_val_reward:
                best_val_reward = mean_val
                best_step = total_steps
                best_state = {k: v.clone() for k, v in policy.state_dict().items()}
                print(f"    New best!")

            elif total_steps - best_step >= PATIENCE:
                print(f"  Early stop at {total_steps:,}")
                break

    print(f"\nTraining done in {time.time()-train_t0:.0f}s, best at step {best_step:,}")

    # Load best
    if best_state is not None:
        policy.load_state_dict(best_state)

    # Full evaluation
    print("\n" + "=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    val_results = evaluate_split(policy, val_data, "VALIDATION")
    test_results = evaluate_split(policy, test_data, "TEST")

    print(f"\n  VAL vs TEST gap:")
    for m in ['mean_reward', 'win_rate', 'sharpe']:
        v, t_ = val_results[m], test_results[m]
        gap = abs(v - t_) / max(abs(v), 0.001) * 100
        print(f"    {m}: val={v}  test={t_}  gap={gap:.0f}%")

    print(f"\n  Total: {time.time()-t0:.0f}s")

    out = Path('output')
    out.mkdir(parents=True, exist_ok=True)
    json.dump({'val': val_results, 'test': test_results,
               'best_step': best_step, 'best_val_reward': float(best_val_reward)},
              open(out / 'rl_results_v3.json', 'w'), indent=2)
    print(f"  Saved to {out / 'rl_results_v3.json'}")


if __name__ == '__main__':
    main()
