"""
RL Experiment: Vol-gated, MFE-reward PPO trading agent.

State: 600 bins × 20 features (60s lookback at 100ms) + predicted_mfe scalar
Action: 0=flat, 1=long, 2=short
Vol-gate: can only open when predicted_mfe > 20 ticks
Reward: direction × (exit - entry) / 0.25 - 3 (RT cost)
Exit: agent chooses flat, OR max hold 300s, OR hard stop -15 ticks
"""
import sys
import time
import json
import numpy as np
from pathlib import Path
from collections import defaultdict

sys.stdout.reconfigure(line_buffering=True)

import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback

BINS_DIR = Path('output/mamba_bins')
PROC_DIR = Path('nq_ts_rl_work/data/processed_v3')
TICK_SIZE = 0.25
N_FEATURES = 20
LOOKBACK = 600      # 60s at 100ms
MAX_HOLD = 3000     # 300s at 100ms
HARD_STOP = -15.0   # ticks
VOL_GATE = 20.0     # ticks
RT_COST = 3.0       # ticks


# ═══════════════════════════════════════════════════════════
# Step 1: Pre-train LGBM vol model for predicted_mfe
# ═══════════════════════════════════════════════════════════

def pretrain_vol_model(proc_files_train):
    """Train LGBM to predict mfe_up + mfe_down from v3 features at prediction points.
    Then we'll use it to predict at every bar using the 20 mamba_bins features."""
    import lightgbm as lgb
    from scipy.stats import spearmanr

    print("Pre-training vol model (LGBM on mfe_total)...")
    HORIZON_BARS = 3000
    STEP = 10

    all_X, all_y = [], []
    for pf in proc_files_train[::3]:  # every 3rd day for speed
        d = np.load(pf, allow_pickle=True)
        mid = d['mid'].astype(np.float64)
        pp = d['prediction_points'].astype(np.int64)
        X = d['v3_features_sampled'].astype(np.float32)
        n_mid = len(mid)

        check_points = np.arange(STEP, HORIZON_BARS + 1, STEP)
        mfe_total = np.full(len(pp), np.nan)
        for i in range(len(pp)):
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
            mfe_total[i] = float(np.max(diffs) + np.max(-diffs))

        valid = np.isfinite(mfe_total) & np.all(np.isfinite(X), axis=1)
        vidx = np.where(valid)[0][::5]
        all_X.append(X[vidx])
        all_y.append(mfe_total[vidx])

    X = np.vstack(all_X)
    y = np.concatenate(all_y)
    print(f"  Vol model: {len(X):,} samples, mean_mfe_total={y.mean():.1f}")

    params = {
        'objective': 'regression', 'metric': 'mae',
        'num_leaves': 31, 'learning_rate': 0.05,
        'feature_fraction': 0.8, 'bagging_fraction': 0.8, 'bagging_freq': 1,
        'verbose': -1, 'n_jobs': 4,
    }
    dtrain = lgb.Dataset(X, label=y)
    model = lgb.train(params, dtrain, num_boost_round=100)

    # Quick IC check
    pred = model.predict(X)
    rho, _ = spearmanr(pred, y)
    print(f"  In-sample IC={rho:.4f}")

    return model


def predict_vol_for_day(vol_model, bins_data, mid):
    """Predict mfe_total at every bar using the 20 mamba_bins features.
    vol_model was trained on 94 features, so we retrain a simpler one on 20."""
    # Actually, let's just use a simple heuristic: realized vol over last 60s
    # This avoids the feature mismatch problem
    n = len(mid)
    vol = np.zeros(n, dtype=np.float32)
    for i in range(600, n):
        window = mid[i-600:i+1]
        ok = window > 0
        if ok.sum() < 100:
            continue
        returns = np.diff(window[ok]) / TICK_SIZE
        vol[i] = np.std(returns) * np.sqrt(600)  # scale to ~5min
    return vol


def predict_vol_for_day_v2(bins_data, mid):
    """Compute predicted MFE proxy from bins features.
    Use rolling volatility of mid over 60s as proxy for expected MFE."""
    n = len(mid)
    pred_mfe = np.zeros(n, dtype=np.float32)

    # Rolling max-min range over 60s (600 bars) — better MFE proxy
    for start in range(0, n - 600, 100):  # compute every 10s, interpolate
        end = min(start + 600, n)
        window = mid[start:end]
        ok = window > 0
        if ok.sum() < 100:
            continue
        range_ticks = (window[ok].max() - window[ok].min()) / TICK_SIZE
        for j in range(start, min(start + 100, n)):
            pred_mfe[j] = range_ticks

    # Fill remaining with forward fill
    for i in range(1, n):
        if pred_mfe[i] == 0:
            pred_mfe[i] = pred_mfe[i-1]

    return pred_mfe


# ═══════════════════════════════════════════════════════════
# Step 2: Trading Environment
# ═══════════════════════════════════════════════════════════

class TradingEnv(gym.Env):
    """Single-day trading environment."""
    metadata = {'render_modes': []}

    def __init__(self, day_data_list, env_id=0):
        super().__init__()
        self.day_data_list = day_data_list
        self.env_id = env_id
        self.n_days = len(day_data_list)

        # State: flattened (600 × 20) + predicted_mfe + position + hold_time + unrealized_pnl
        state_dim = LOOKBACK * N_FEATURES + 4
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(state_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(3)  # 0=flat, 1=long, 2=short

        self.current_day_idx = 0
        self._load_day(0)

    def _load_day(self, day_idx):
        d = self.day_data_list[day_idx % self.n_days]
        self.bins = d['bins']        # (T, 20)
        self.mid = d['mid']          # (T,)
        self.pred_mfe = d['pred_mfe']  # (T,)
        self.T = len(self.mid)

        # Normalize bins per day (z-score)
        self.bins_mean = np.nanmean(self.bins[:LOOKBACK*2], axis=0, keepdims=True)
        self.bins_std = np.nanstd(self.bins[:LOOKBACK*2], axis=0, keepdims=True)
        self.bins_std = np.where(self.bins_std < 1e-8, 1.0, self.bins_std)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_day_idx = (self.current_day_idx + 1) % self.n_days
        self._load_day(self.current_day_idx)

        self.t = LOOKBACK  # start after lookback
        self.position = 0  # 0=flat, 1=long, -1=short
        self.entry_price = 0.0
        self.hold_time = 0
        self.episode_trades = []
        self.total_reward = 0.0

        return self._get_obs(), {}

    def _get_obs(self):
        # Get last 600 bars of bins features
        start = max(0, self.t - LOOKBACK)
        window = self.bins[start:self.t].copy()  # (<=600, 20)

        # Normalize
        window = (window - self.bins_mean) / self.bins_std

        # Pad if needed
        if len(window) < LOOKBACK:
            pad = np.zeros((LOOKBACK - len(window), N_FEATURES), dtype=np.float32)
            window = np.vstack([pad, window])

        flat = window.flatten()  # (12000,)

        # Extra features
        pred_mfe_norm = self.pred_mfe[self.t] / 50.0  # normalize
        pos_feat = float(self.position)
        hold_feat = self.hold_time / MAX_HOLD
        unrealized = 0.0
        if self.position != 0 and self.mid[self.t] > 0 and self.entry_price > 0:
            unrealized = self.position * (self.mid[self.t] - self.entry_price) / TICK_SIZE / 20.0

        extra = np.array([pred_mfe_norm, pos_feat, hold_feat, unrealized], dtype=np.float32)
        return np.concatenate([flat, extra])

    def step(self, action):
        reward = 0.0
        info = {}

        current_mid = self.mid[self.t]

        # Vol gate: can only open position if pred_mfe > VOL_GATE
        can_open = self.pred_mfe[self.t] > VOL_GATE

        if self.position == 0:
            # Currently flat
            if action == 1 and can_open:  # go long
                self.position = 1
                self.entry_price = current_mid
                self.hold_time = 0
            elif action == 2 and can_open:  # go short
                self.position = -1
                self.entry_price = current_mid
                self.hold_time = 0
        else:
            self.hold_time += 1
            unrealized_ticks = self.position * (current_mid - self.entry_price) / TICK_SIZE

            # Check forced exit conditions
            force_exit = False
            if action == 0:  # agent wants flat
                force_exit = True
            elif self.hold_time >= MAX_HOLD:  # max hold
                force_exit = True
            elif unrealized_ticks <= HARD_STOP:  # hard stop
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

        # End of day
        terminated = False
        truncated = False
        if self.t >= self.T - 1:
            # Force close any open position
            if self.position != 0 and self.mid[self.t-1] > 0:
                unrealized = self.position * (self.mid[self.t-1] - self.entry_price) / TICK_SIZE
                reward += unrealized - RT_COST
                self.total_reward += unrealized - RT_COST
            truncated = True

        obs = self._get_obs() if not truncated else np.zeros(self.observation_space.shape, dtype=np.float32)
        return obs, reward, terminated, truncated, info


# ═══════════════════════════════════════════════════════════
# Step 3: Data loading
# ═══════════════════════════════════════════════════════════

def load_day_data(proc_file, bins_file):
    """Load and align one day of data."""
    d = np.load(proc_file, allow_pickle=True)
    mid = d['mid'].astype(np.float64)

    if bins_file is not None and bins_file.exists():
        bins = np.load(bins_file).astype(np.float32)
    else:
        bins = np.zeros((len(mid), N_FEATURES), dtype=np.float32)

    # Align lengths
    min_len = min(len(mid), len(bins))
    mid = mid[:min_len]
    bins = bins[:min_len]

    # Compute predicted MFE proxy
    pred_mfe = predict_vol_for_day_v2(bins, mid)

    return {
        'bins': bins,
        'mid': mid,
        'pred_mfe': pred_mfe,
        'date': str(d['date']) if 'date' in d else proc_file.stem,
    }


def load_split_data(proc_files, bins_map):
    """Load all days for a split."""
    data = []
    for pf in proc_files:
        date = pf.stem
        bf = bins_map.get(date)
        dd = load_day_data(pf, bf)
        data.append(dd)
    return data


# ═══════════════════════════════════════════════════════════
# Step 4: Evaluation
# ═══════════════════════════════════════════════════════════

def evaluate(model, day_data_list, split_name="val"):
    """Run trained model on each day, collect trade stats."""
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

    # Metrics
    n_days = len(day_data_list)
    n_trades = len(all_trades)
    trades_per_day = n_trades / max(n_days, 1)

    if n_trades > 0:
        pnls = np.array([t['net_pnl'] for t in all_trades])
        gross_pnls = np.array([t['gross_pnl'] for t in all_trades])
        mean_reward = float(pnls.mean())
        wr = float((pnls > 0).mean())
        mean_hold = float(np.mean([t['hold_bars'] for t in all_trades])) * 0.1  # seconds
    else:
        mean_reward = 0.0
        wr = 0.0
        mean_hold = 0.0

    daily_pnl = np.array(daily_pnl)
    if daily_pnl.std() > 0:
        sharpe = float(daily_pnl.mean() / daily_pnl.std() * np.sqrt(252))
    else:
        sharpe = 0.0

    cumulative = np.cumsum(daily_pnl)
    max_dd = 0.0
    peak = cumulative[0]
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

    # Top/bottom days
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
        'max_dd': round(max_dd, 1),
        'total_pnl': round(float(daily_pnl.sum()), 1),
        'n_trades': n_trades,
        'daily_pnl': [round(x, 1) for x in daily_pnl],
    }


# ═══════════════════════════════════════════════════════════
# Step 5: Validation callback
# ═══════════════════════════════════════════════════════════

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
            # Quick eval on 5 val days for speed
            sample_days = self.val_data[:min(5, len(self.val_data))]
            env = TradingEnv(sample_days)
            total_reward = 0
            n_episodes = min(5, len(sample_days))
            for _ in range(n_episodes):
                obs, _ = env.reset()
                done = False
                ep_reward = 0
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, info = env.step(int(action))
                    ep_reward += reward
                    done = terminated or truncated
                total_reward += ep_reward

            mean_reward = total_reward / n_episodes
            print(f"  [Step {self.num_timesteps:,}] Val mean reward: {mean_reward:.1f}")

            if mean_reward > self.best_val_reward:
                self.best_val_reward = mean_reward
                self.best_step = self.num_timesteps
                save_path = 'output/rl_best_model'
                self.model.save(save_path)
                self.best_model_path = save_path
                print(f"    New best! Saved.")

            elif self.num_timesteps - self.best_step >= self.patience:
                print(f"  Early stop: no improvement for {self.patience:,} steps")
                return False

        return True


# ═══════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════

def make_env(day_data_list, env_id):
    def _init():
        return TradingEnv(day_data_list, env_id=env_id)
    return _init


def main():
    t0 = time.time()

    # Discover files
    proc_files = sorted(PROC_DIR.glob('*.npz'))
    bins_files = sorted(BINS_DIR.glob('mamba_bins_*.npy'))
    bins_map = {bf.stem.replace('mamba_bins_', ''): bf for bf in bins_files}

    n_total = len(proc_files)
    print(f"Total days: {n_total}")

    # Split: 100 train, 24 val, rest test (with 1-day embargo)
    train_files = proc_files[:100]
    val_files = proc_files[101:125]    # skip day 100 (embargo)
    test_files = proc_files[126:]      # skip day 125 (embargo)

    print(f"Train: {len(train_files)} days ({train_files[0].stem} - {train_files[-1].stem})")
    print(f"Val:   {len(val_files)} days ({val_files[0].stem} - {val_files[-1].stem})")
    print(f"Test:  {len(test_files)} days ({test_files[0].stem} - {test_files[-1].stem})")

    # Load data
    print("\nLoading training data...")
    train_data = load_split_data(train_files, bins_map)
    print(f"  Loaded {len(train_data)} days")

    print("Loading validation data...")
    val_data = load_split_data(val_files, bins_map)
    print(f"  Loaded {len(val_data)} days")

    print("Loading test data...")
    test_data = load_split_data(test_files, bins_map)
    print(f"  Loaded {len(test_data)} days")

    # Vol gate stats
    gate_rates = []
    for dd in train_data:
        above = (dd['pred_mfe'] > VOL_GATE).mean()
        gate_rates.append(above)
    print(f"\nVol gate (>{VOL_GATE} ticks): {np.mean(gate_rates):.1%} of bars pass (train)")

    # Create vectorized training envs
    print("\nCreating training environments...")
    n_envs = 4
    env = SubprocVecEnv([make_env(train_data, i) for i in range(n_envs)])

    # PPO
    print("Initializing PPO...")
    model = PPO(
        'MlpPolicy',
        env,
        learning_rate=3e-4,
        gamma=0.99,
        clip_range=0.2,
        batch_size=256,
        n_steps=2048,
        n_epochs=10,
        verbose=0,
        policy_kwargs=dict(net_arch=[256, 128]),
        device='cpu',
    )

    # Train
    print(f"\nTraining PPO (max 500K steps, eval every 50K)...")
    callback = ValCallback(val_data, eval_freq=50000, patience=100000)

    train_t0 = time.time()
    model.learn(total_timesteps=500000, callback=callback, progress_bar=False)
    print(f"Training done in {time.time()-train_t0:.0f}s")

    # Load best model
    if callback.best_model_path:
        print(f"\nLoading best model from step {callback.best_step:,}")
        model = PPO.load(callback.best_model_path)
    else:
        print("\nNo best model saved, using final model")

    # Evaluate
    print("\n" + "=" * 65)
    print("  EVALUATION")
    print("=" * 65)

    val_results = evaluate(model, val_data, "VALIDATION")
    test_results = evaluate(model, test_data, "TEST")

    # Gap analysis
    print(f"\n  VAL vs TEST gap:")
    for metric in ['mean_reward', 'win_rate', 'sharpe']:
        v = val_results[metric]
        t = test_results[metric]
        if abs(v) > 0.001:
            gap_pct = abs(v - t) / abs(v) * 100
            print(f"    {metric}: val={v}  test={t}  gap={gap_pct:.0f}%")
        else:
            print(f"    {metric}: val={v}  test={t}")

    print(f"\n  Total time: {time.time()-t0:.0f}s")

    # Save results
    out = Path('output')
    out.mkdir(parents=True, exist_ok=True)
    json.dump({'val': val_results, 'test': test_results,
               'best_step': callback.best_step,
               'best_val_reward': float(callback.best_val_reward)},
              open(out / 'rl_results.json', 'w'), indent=2)
    print(f"  Saved to {out / 'rl_results.json'}")

    env.close()


if __name__ == '__main__':
    main()
