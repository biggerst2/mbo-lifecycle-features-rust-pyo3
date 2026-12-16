"""
RL Experiment v2: Vol-gated PPO with COMPACT observation.

Instead of 600×20 flattened (12K), use summary stats of 60s window:
  Per feature: mean, std, last_value, trend (last 10s mean - first 10s mean)
  = 20 × 4 = 80 features + 4 extras = 84 dim

This makes SubprocVecEnv fast and PPO tractable.
"""
import sys
import time
import json
import numpy as np
from pathlib import Path

sys.stdout.reconfigure(line_buffering=True)

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback

BINS_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
TICK_SIZE = 0.25
N_FEATURES = 20
LOOKBACK = 600      # 60s
MAX_HOLD = 3000     # 300s
HARD_STOP = -15.0   # ticks
VOL_GATE = 20.0     # ticks
RT_COST = 3.0       # ticks


def compute_pred_mfe(mid):
    """Rolling 60s range in ticks as MFE proxy — vectorized."""
    from scipy.ndimage import maximum_filter1d, minimum_filter1d
    n = len(mid)
    # Replace zeros/negatives with nan for proper max/min
    m = mid.copy()
    m[m <= 0] = np.nan
    roll_max = maximum_filter1d(m, size=601, origin=300)
    roll_min = minimum_filter1d(m, size=601, origin=300)
    pred_mfe = np.where(np.isnan(roll_max) | np.isnan(roll_min), 0,
                        (roll_max - roll_min) / TICK_SIZE).astype(np.float32)
    # Zero out first LOOKBACK bars
    pred_mfe[:LOOKBACK] = 0
    return pred_mfe


def precompute_summary_features(bins):
    """Pre-compute rolling summary stats — fully vectorized with cumsum."""
    T, F = bins.shape
    W = LOOKBACK  # 600

    # Pad front with zeros
    summary = np.zeros((T, F * 4), dtype=np.float32)
    if T <= W:
        return summary

    # Rolling mean via cumsum
    cs = np.cumsum(bins, axis=0)         # (T, F)
    cs2 = np.cumsum(bins ** 2, axis=0)   # for variance

    # mean[t] = (cs[t] - cs[t-W]) / W for t >= W
    roll_sum = cs[W:] - cs[:-W]          # (T-W, F)
    roll_mean = roll_sum / W

    roll_sq_sum = cs2[W:] - cs2[:-W]
    roll_var = roll_sq_sum / W - roll_mean ** 2
    roll_var = np.maximum(roll_var, 0)
    roll_std = np.sqrt(roll_var)

    # last value = bins[t-1] for t >= W
    roll_last = bins[W-1:-1] if T > W else bins[W-1:W-1]

    # trend: mean of last 100 - mean of first 100 within the W-bar window
    # For bar t (t >= W): last 100 = [t-100, t), first 100 = [t-W, t-W+100)
    n_valid = T - W
    # last 100 sum = cs[t] - cs[t-100] for t in [W, T)
    cs_last100 = cs[W:W+n_valid] - cs[W-100:W-100+n_valid]
    # first 100 sum = cs[t-W+100] - cs[t-W] for t in [W, T)
    cs_first100 = cs[100:100+n_valid] - cs[0:n_valid]
    roll_trend = (cs_last100 - cs_first100) / 100.0

    n = min(n_valid, len(roll_mean))
    summary[W:W+n, :F] = roll_mean[:n].astype(np.float32)
    summary[W:W+n, F:2*F] = roll_std[:n].astype(np.float32)
    summary[W:W+n, 2*F:3*F] = roll_last[:n].astype(np.float32)
    summary[W:W+n, 3*F:4*F] = roll_trend[:n].astype(np.float32)

    return summary


class TradingEnv(gym.Env):
    metadata = {'render_modes': []}

    def __init__(self, day_data_list, env_id=0):
        super().__init__()
        self.day_data_list = day_data_list
        self.env_id = env_id
        self.n_days = len(day_data_list)

        # Compact state: 80 summary + 4 extras
        state_dim = N_FEATURES * 4 + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)
        self.current_day_idx = env_id % self.n_days
        self._load_day(self.current_day_idx)

    def _load_day(self, day_idx):
        d = self.day_data_list[day_idx % self.n_days]
        self.summary = d['summary']  # (T, 80) pre-computed
        self.mid = d['mid']
        self.pred_mfe = d['pred_mfe']
        self.T = len(self.mid)

        # Normalize summary features
        valid_rows = self.summary[LOOKBACK:LOOKBACK+1000]
        self.s_mean = valid_rows.mean(axis=0, keepdims=True)
        self.s_std = valid_rows.std(axis=0, keepdims=True)
        self.s_std = np.where(self.s_std < 1e-8, 1.0, self.s_std)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_day_idx = (self.current_day_idx + 1) % self.n_days
        self._load_day(self.current_day_idx)
        self.t = LOOKBACK
        self.position = 0
        self.entry_price = 0.0
        self.hold_time = 0
        self.episode_trades = []
        self.total_reward = 0.0
        return self._get_obs(), {}

    def _get_obs(self):
        s = (self.summary[self.t] - self.s_mean[0]) / self.s_std[0]
        pred_mfe_norm = self.pred_mfe[self.t] / 50.0
        pos_feat = float(self.position)
        hold_feat = self.hold_time / MAX_HOLD
        unrealized = 0.0
        if self.position != 0 and self.mid[self.t] > 0 and self.entry_price > 0:
            unrealized = self.position * (self.mid[self.t] - self.entry_price) / TICK_SIZE / 20.0
        extra = np.array([pred_mfe_norm, pos_feat, hold_feat, unrealized], dtype=np.float32)
        return np.concatenate([s, extra])

    def step(self, action):
        reward = 0.0
        current_mid = self.mid[self.t]
        can_open = self.pred_mfe[self.t] > VOL_GATE

        if self.position == 0:
            if action == 1 and can_open:
                self.position = 1
                self.entry_price = current_mid
                self.hold_time = 0
            elif action == 2 and can_open:
                self.position = -1
                self.entry_price = current_mid
                self.hold_time = 0
        else:
            self.hold_time += 1
            unrealized_ticks = self.position * (current_mid - self.entry_price) / TICK_SIZE

            force_exit = False
            if action == 0:
                force_exit = True
            elif self.hold_time >= MAX_HOLD:
                force_exit = True
            elif unrealized_ticks <= HARD_STOP:
                force_exit = True

            if force_exit:
                gross_pnl = unrealized_ticks
                reward = gross_pnl - RT_COST
                self.episode_trades.append({
                    'entry_t': self.t - self.hold_time,
                    'exit_t': self.t,
                    'direction': self.position,
                    'gross_pnl': float(gross_pnl),
                    'net_pnl': float(reward),
                    'hold_bars': self.hold_time,
                })
                self.position = 0
                self.entry_price = 0.0
                self.hold_time = 0

        self.t += 1
        self.total_reward += reward

        terminated = False
        truncated = False
        if self.t >= self.T - 1:
            if self.position != 0 and self.mid[self.t-1] > 0:
                unrealized = self.position * (self.mid[self.t-1] - self.entry_price) / TICK_SIZE
                reward += unrealized - RT_COST
                self.total_reward += unrealized - RT_COST
            truncated = True

        obs = self._get_obs() if not truncated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, reward, terminated, truncated, info if 'info' in dir() else {}


def load_day_data(proc_file, bins_file):
    d = np.load(proc_file, allow_pickle=True)
    mid = d['mid'].astype(np.float64)

    if bins_file is not None and bins_file.exists():
        bins = np.load(bins_file).astype(np.float32)
    else:
        bins = np.zeros((len(mid), N_FEATURES), dtype=np.float32)

    min_len = min(len(mid), len(bins))
    mid = mid[:min_len]
    bins = bins[:min_len]

    pred_mfe = compute_pred_mfe(mid)
    summary = precompute_summary_features(bins)

    return {
        'summary': summary,
        'mid': mid,
        'pred_mfe': pred_mfe,
        'date': str(d['date']) if 'date' in d else proc_file.stem,
    }


def load_split_data(proc_files, bins_map, split_name=""):
    data = []
    for di, pf in enumerate(proc_files):
        date = pf.stem
        bf = bins_map.get(date)
        dd = load_day_data(pf, bf)
        data.append(dd)
        if (di + 1) % 20 == 0:
            print(f"    {split_name} {di+1}/{len(proc_files)}")
    return data


def evaluate(model, day_data_list, split_name="val"):
    all_trades = []
    daily_pnl = []

    for di, dd in enumerate(day_data_list):
        env = TradingEnv([dd], env_id=0)
        obs, _ = env.reset()
        done = False
        day_reward = 0.0

        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(int(action))
            day_reward += reward
            done = terminated or truncated

        for tr in env.episode_trades:
            tr['day'] = di
            tr['date'] = dd.get('date', f'day_{di}')
        all_trades.extend(env.episode_trades)
        daily_pnl.append(day_reward)

    n_days = len(day_data_list)
    n_trades = len(all_trades)
    trades_per_day = n_trades / max(n_days, 1)

    if n_trades > 0:
        pnls = np.array([t['net_pnl'] for t in all_trades])
        mean_reward = float(pnls.mean())
        wr = float((pnls > 0).mean())
        mean_hold = float(np.mean([t['hold_bars'] for t in all_trades])) * 0.1
    else:
        mean_reward = 0.0
        wr = 0.0
        mean_hold = 0.0

    daily_pnl = np.array(daily_pnl)
    sharpe = float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(252)) if daily_pnl.std() > 0 else 0.0

    cumulative = np.cumsum(daily_pnl)
    max_dd = 0.0
    peak = -np.inf
    for v in cumulative:
        if v > peak:
            peak = v
        dd = peak - v
        if dd > max_dd:
            max_dd = dd

    print(f"\n  {split_name} results ({n_days} days, {n_trades} trades):")
    print(f"    Mean reward/trade: {mean_reward:.2f} ticks")
    print(f"    Trades/day:        {trades_per_day:.1f}")
    print(f"    Win rate:          {wr:.1%}")
    print(f"    Mean hold time:    {mean_hold:.1f}s")
    print(f"    Sharpe (annual):   {sharpe:.2f}")
    print(f"    Max drawdown:      {max_dd:.1f} ticks")
    print(f"    Total PnL:         {daily_pnl.sum():.1f} ticks")

    sorted_idx = np.argsort(daily_pnl)
    print(f"\n    Bottom 3 days:")
    for i in sorted_idx[:3]:
        date = day_data_list[i].get('date', f'day_{i}')
        print(f"      {date}: {daily_pnl[i]:.1f} ticks")
    print(f"    Top 3 days:")
    for i in sorted_idx[-3:]:
        date = day_data_list[i].get('date', f'day_{i}')
        print(f"      {date}: {daily_pnl[i]:.1f} ticks")

    return {
        'mean_reward': round(mean_reward, 2),
        'trades_per_day': round(trades_per_day, 1),
        'win_rate': round(wr, 4),
        'mean_hold_s': round(mean_hold, 1),
        'sharpe': round(sharpe, 2),
        'max_dd': round(float(max_dd), 1),
        'total_pnl': round(float(daily_pnl.sum()), 1),
        'n_trades': n_trades,
        'daily_pnl': [round(float(x), 1) for x in daily_pnl],
    }


class ValCallback(BaseCallback):
    def __init__(self, val_data, eval_freq=50000, patience=100000, verbose=1):
        super().__init__(verbose)
        self.val_data = val_data
        self.eval_freq = eval_freq
        self.patience = patience
        self.best_val_reward = -np.inf
        self.best_step = 0
        self.best_model_path = None

    def _on_step(self):
        if self.num_timesteps % self.eval_freq == 0 and self.num_timesteps > 0:
            sample_days = self.val_data[:5]
            env = TradingEnv(sample_days)
            total_reward = 0
            n_ep = min(5, len(sample_days))
            for _ in range(n_ep):
                obs, _ = env.reset()
                done = False
                ep_r = 0
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(int(action))
                    ep_r += reward
                    done = terminated or truncated
                total_reward += ep_r

            mean_r = total_reward / n_ep
            print(f"  [Step {self.num_timesteps:,}] Val mean reward: {mean_r:.1f}", flush=True)

            if mean_r > self.best_val_reward:
                self.best_val_reward = mean_r
                self.best_step = self.num_timesteps
                save_path = 'output/rl_best_model_v2'
                self.model.save(save_path)
                self.best_model_path = save_path
                print(f"    New best! Saved.", flush=True)
            elif self.num_timesteps - self.best_step >= self.patience:
                print(f"  Early stop at {self.num_timesteps:,} steps", flush=True)
                return False
        return True


def main():
    t0 = time.time()

    proc_files = sorted(PROC_DIR.glob('*.npz'))
    bins_files = sorted(BINS_DIR.glob('mamba_bins_*.npy'))
    bins_map = {bf.stem.replace('mamba_bins_', ''): bf for bf in bins_files}

    n_total = len(proc_files)
    print(f"Total days: {n_total}")

    train_files = proc_files[:100]
    val_files = proc_files[101:125]
    test_files = proc_files[126:]

    print(f"Train: {len(train_files)} days ({train_files[0].stem} - {train_files[-1].stem})")
    print(f"Val:   {len(val_files)} days ({val_files[0].stem} - {val_files[-1].stem})")
    print(f"Test:  {len(test_files)} days ({test_files[0].stem} - {test_files[-1].stem})")

    print("\nLoading data (with pre-computed summary features)...")
    train_data = load_split_data(train_files, bins_map, "train")
    print(f"  Train: {len(train_data)} days loaded")
    val_data = load_split_data(val_files, bins_map, "val")
    print(f"  Val: {len(val_data)} days loaded")
    test_data = load_split_data(test_files, bins_map, "test")
    print(f"  Test: {len(test_data)} days loaded")

    gate_rates = []
    for dd in train_data:
        above = (dd['pred_mfe'][LOOKBACK:] > VOL_GATE).mean()
        gate_rates.append(above)
    print(f"\nVol gate (>{VOL_GATE} ticks): {np.mean(gate_rates):.1%} bars pass (train)")

    print("\nInitializing PPO (obs_dim=84, net=[256,128])...")
    n_envs = 4
    env = DummyVecEnv([lambda i=i: TradingEnv(train_data, env_id=i) for i in range(n_envs)])

    model = PPO(
        'MlpPolicy', env,
        learning_rate=3e-4, gamma=0.99, clip_range=0.2,
        batch_size=256, n_steps=2048, n_epochs=10,
        verbose=0,
        policy_kwargs=dict(net_arch=[256, 128]),
        device='cpu',
    )

    print(f"Training PPO (max 500K steps)...\n")
    callback = ValCallback(val_data, eval_freq=50000, patience=100000)
    train_t0 = time.time()
    model.learn(total_timesteps=500000, callback=callback, progress_bar=False)
    print(f"\nTraining done in {time.time()-train_t0:.0f}s")

    if callback.best_model_path:
        print(f"Loading best model from step {callback.best_step:,}")
        model = PPO.load(callback.best_model_path)

    print("\n" + "=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    val_results = evaluate(model, val_data, "VALIDATION")
    test_results = evaluate(model, test_data, "TEST")

    print(f"\n  VAL vs TEST gap:")
    for metric in ['mean_reward', 'win_rate', 'sharpe']:
        v = val_results[metric]
        t_ = test_results[metric]
        if abs(v) > 0.001:
            gap = abs(v - t_) / abs(v) * 100
            print(f"    {metric}: val={v}  test={t_}  gap={gap:.0f}%")
        else:
            print(f"    {metric}: val={v}  test={t_}")

    print(f"\n  Total: {time.time()-t0:.0f}s")

    out = Path('output')
    json.dump({'val': val_results, 'test': test_results,
               'best_step': callback.best_step,
               'best_val_reward': float(callback.best_val_reward)},
              open(out / 'rl_results_v2.json', 'w'), indent=2)


if __name__ == '__main__':
    main()
